# Modos de mobilidade dos VE

Versão em inglês: [../mobility_modes.md](../mobility_modes.md).

| Modo | Quando usar | Fluxo de dados |
|---|---|---|
| CSV de carregamento padrão | Usa um dataset do CityLearn ou pretende um benchmark com as chegadas e partidas existentes. | CSV de carregamento → CityLearn |
| Trajeto pré-gerado no SUMO | Pretende comparar políticas de carregamento com percursos e visitas a carregadores fixos. | Execução do SUMO → `citylearn convert_sumo_trace` → CSV de carregamento com energia de viagem → CityLearn |
| Acoplamento em tempo real com o SUMO | As decisões de carga ou descarga podem alterar um percurso, a duração de uma paragem ou a escolha de carregador. | SUMO ⇄ adaptador TraCI (`MobilityProvider`) ⇄ CityLearn, uma vez por intervalo de controlo |

## CSV de carregamento padrão

1. Indique o ficheiro de horários de cada carregador na entrada `charger_simulation` do esquema.
2. Crie o ambiente com `CityLearnEnv("schema.json")` e execute uma política com os métodos habituais de reinicialização e avanço.

O horário fornece os estados dos carregadores, os identificadores dos VE, os tempos de partida e as referências de SOC à chegada. Consulte as [colunas da simulação de carregadores](dataset_reference.md#colunas-da-simulação-de-carregadores).

## Trajeto pré-gerado no SUMO

O SUMO regista as viagens uma vez e o comando `citylearn convert_sumo_trace` converte as paragens e os níveis de bateria registados em horários de carregamento. Todas as políticas reproduzem depois as mesmas viagens.

1. Prepare o cenário do SUMO. Equipe cada VE participante com um dispositivo de bateria e uma classe de emissões elétrica. A simulação de referência não carrega, pelo que a carga inicial de cada VE tem de cobrir todas as suas viagens, também num trajeto de vários dias. O conversor rejeita uma simulação em que a bateria de um VE se esgota antes da sua última chegada a uma paragem associada, porque o SUMO mantém então a bateria em 0 Wh e subestima as viagens seguintes. Defina potência de carregamento nula em todas as estações de carregamento do SUMO. Associe cada carregador do CityLearn a uma área de estacionamento ou estação de carregamento do SUMO.
2. Execute o SUMO até ao fim das paragens associadas e registe as saídas das paragens e da bateria:

   ```console
   sumo -c scenario.sumocfg --precision 6 --stop-output stops.xml --stop-output.write-unfinished true --battery-output battery.xml --battery-output.precision 6
   ```

   A opção `--stop-output.write-unfinished true` regista as paragens que ainda decorrem quando o SUMO termina. O conversor rejeita uma dessas paragens dentro do horário, porque a hora de partida é desconhecida. A opção `--precision 6` escreve as horas das paragens e da bateria ao milissegundo, para que o conversor encontre as amostras da bateria com qualquer duração do passo do SUMO.

3. Escreva a carga inicial armazenada em Wh de cada VE no ficheiro `initial-charge.json`. Use o valor da configuração da bateria de cada VE no SUMO, porque a primeira linha da saída da bateria pode já incluir circulação.

   ```json
   {"ev_1": 20000}
   ```

4. Converta as saídas. Repita `--charger SUMO_STOP_ID CSV` para cada carregador. Indique em `--step-seconds` o valor de `seconds_per_time_step` do dataset e em `--steps` o seu número de linhas. Acrescente `--sumo-step-seconds` quando o passo do SUMO tiver uma duração diferente de 1 segundo.

   ```console
   citylearn convert_sumo_trace stops.xml battery.xml --initial-charge-wh initial-charge.json --charger depot charger_depot.csv --step-seconds 60 --steps 1440 --required-soc-departure 0.8
   ```

5. Aponte a entrada `charger_simulation` de cada carregador para o respetivo CSV. Defina os VE com os identificadores de veículo do SUMO e iguale a capacidade da bateria e o SOC inicial aos da simulação de referência. Execute depois `CityLearnEnv("schema.json")` com cada política.

A linha zero de cada horário começa no instante zero do SUMO. Uma visita ocupa os intervalos do CityLearn contidos por inteiro na sua paragem. O conversor omite as visitas sem um intervalo desse tipo, pelo que um passo mais curto no dataset conserva mais tempo de estacionamento. Cada paragem associada serve no máximo um VE por intervalo. O conversor ignora pontos de passagem e paragens a pedido não realizadas, lê ficheiros `.xml.gz` e rejeita qualquer valor de `energyCharged` diferente de zero de um VE participante, incluindo o carregamento em circulação. Rejeita identificadores de veículo com espaços nas extremidades e identificadores que o pandas lê como valores em falta, como `NA`. Avisa sobre cada identificador de paragem em `--charger` que não corresponde a nenhuma paragem da saída de paragens. A opção `--required-soc-departure` escreve um objetivo de partida em todas as linhas ligadas. Aceita um rácio para todos os VE ou um ficheiro JSON que associa cada identificador de VE a um rácio ou a `null` para nenhum objetivo. Sem objetivo, os KPIs de partida ignoram a sessão. As políticas de referência orientadas por objetivos `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` e `BusinessAsUsualAgent(ev_charge_target='requested')` também não carregam o VE. A opção `--incoming-steps N` marca até N linhas antes de cada chegada como a chegar (estado `2`), com a hora e o SOC de chegada estimados. Essas linhas começam depois da visita anterior do VE e depois da sessão anterior no carregador.

A primeira linha ligada de cada visita contém o SOC à chegada registado no SUMO em `electric_vehicle_estimated_soc_arrival` e a energia de viagem em `electric_vehicle_trip_energy_kwh`. Todas as linhas ligadas contêm o SOC à chegada em `electric_vehicle_current_soc`. Um episódio que começa depois do passo zero do dataset, incluindo um que começa durante uma visita, obtém destas colunas o primeiro SOC de cada VE. A energia de viagem é a carga armazenada à partida menos a carga armazenada à chegada em kWh, conforme definido no [guia do SUMO para simuladores de energia externos](https://sumo.dlr.de/docs/Models/Electric.html#recording_fixed_trips_and_charging_stops). A leitura à partida é `actualBatteryCapacity` no último passo do SUMO da paragem associada anterior. A primeira viagem parte da carga inicial. A leitura à chegada é `actualBatteryCapacity` no passo em que o VE alcança a paragem. A energia regenerada pode tornar a energia de viagem negativa. Na simulação de referência, a bateria só armazena energia regenerada até à sua capacidade, pelo que deve iniciar essa simulação abaixo da carga completa.

O CityLearn aplica a energia de viagem com sinal à carga simulada na bateria de cada política no momento da chegada, mantendo o horário de mobilidade fixo entre políticas. Quando uma política deixa um VE com menos energia armazenada do que a viagem seguinte exige, o SOC à chegada fica limitado a `0.0` enquanto `district_ev_energy_accounting_unserved_trip_energy_kwh` e `district_ev_energy_accounting_depleted_trips_count` quantificam a energia de viagem não servida e o número de chegadas esgotadas. Como uma decisão anterior pode tornar um objetivo posterior inatingível a partir do SOC efetivo à chegada, reporte `ev_departure_audit_*_service_observed_ratio` sobre todas as partidas juntamente com `ev_departure_audit_*_service_feasible_ratio` ([referência de KPIs](kpis_reference.md#veículos-elétricos)).

## Acoplamento em tempo real com o SUMO

Um fornecedor de mobilidade liga uma simulação do SUMO em execução ao CityLearn. O CityLearn chama o fornecedor uma vez por intervalo de controlo. O fornecedor lê a energia de carregamento e o SOC liquidados, avança o SUMO e escreve as ligações seguintes dos carregadores. Cada política corre assim contra a sua própria simulação de tráfego, e as suas decisões de carregamento podem alterar percursos, durações de estacionamento ou escolhas de carregador posteriores. O próprio CityLearn não depende do SUMO nem do TraCI.

1. Marque cada carregador controlado pelo SUMO com `"charger_simulation": {"source": "external"}` e cada VE cujo SOC de condução o SUMO comunica com `"external": true`. Use os identificadores de veículo do SUMO como nomes dos VE e associe cada carregador externo a uma área de estacionamento ou estação de carregamento do SUMO. Defina potência de carregamento nula nas estações do SUMO associadas, para que apenas o CityLearn carregue.
2. Implemente um fornecedor com `reset(env)` e `update(env, time_step)`. `reset` inicia o SUMO e escreve as ligações do passo 0. `update` lê o intervalo terminado com `env.mobility.charger_energy_kwh()` e `env.mobility.vehicle_soc()`, avança o SUMO até `time_step` e escreve o novo estado com `env.mobility.connect()`, `incoming()`, `away()` e `set_vehicle_soc()`.
3. Atribua o fornecedor a `env.mobility_provider` e execute cada política com os métodos habituais de reinicialização e avanço. Inicie uma nova simulação do SUMO para cada política e episódio.

```python
from citylearn.citylearn import CityLearnEnv


class SumoProvider:
    def reset(self, env):
        ...  # Iniciar o SUMO e ligar os VE estacionados no passo 0.

    def update(self, env, time_step):
        settled_kwh = env.mobility.charger_energy_kwh("charger_1_1")
        ...  # Passar settled_kwh ou env.mobility.vehicle_soc("EV_1") ao SUMO e avançar o SUMO até time_step.
        ...  # Escrever o novo estado com connect(), incoming(), away() ou set_vehicle_soc().


env = CityLearnEnv("schema.json")
env.mobility_provider = SumoProvider()
observations, info = env.reset()
```

As observações devolvidas por `step()` já incluem as ligações escritas em `update`. Uma ligação mantém-se durante intervalos de controlo inteiros, pelo que o passo do dataset deve ser um múltiplo do passo do SUMO. Uma paragem mais curta do que um intervalo pode ocorrer entre duas amostras. A referência business-as-usual repete as ligações e as variações de SOC observadas, pelo que mantém fixa a mobilidade realizada. Para medir como outra política altera os percursos ou o estacionamento, execute essa política na sua própria simulação do SUMO. Um VE cujo horário de carregamento reproduz energia de viagem fixa segue esse horário, pelo que o fornecedor não o pode ligar, anunciar nem definir o seu SOC. Implemente `comparison_identity()` no fornecedor, porque `compare_manifests` só emparelha execuções em tempo real quando ambas indicam as mesmas entradas de mobilidade. O guia [Fornecedores externos de mobilidade](mobility_provider.md) especifica os métodos e as regras de escrita e apresenta um exemplo completo com a [interface Python do TraCI no SUMO](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html).
