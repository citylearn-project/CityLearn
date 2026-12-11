# Modos de mobilidade dos VE

Versão em inglês: [../mobility_modes.md](../mobility_modes.md).

| Modo | Quando usar | Fluxo de dados |
|---|---|---|
| CSV de carregamento padrão | Usa um dataset do CityLearn ou pretende um benchmark com as chegadas e partidas existentes. | CSV de carregamento → CityLearn |
| Trajeto pré-gerado no SUMO | Pretende comparar políticas de carregamento com percursos e visitas a carregadores fixos. | Execução do SUMO → `citylearn convert_sumo_trace` → CSV de carregamento com energia de viagem → CityLearn |
| Acoplamento em tempo real com o SUMO | As decisões de carga ou descarga podem alterar um percurso, a duração de uma paragem ou a escolha de carregador. | SUMO ⇄ fornecedor de mobilidade ⇄ CityLearn |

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

O acoplamento em tempo real liga o CityLearn a um simulador de tráfego em execução quando as decisões de carga ou despacho V2G alteram o percurso, a duração do estacionamento ou a escolha de estação durante o episódio. Num ciclo externo de co-simulação, a camada de acoplamento inicia o SUMO em `reset()` para comunicar os veículos inicialmente estacionados e, em cada `step()` do CityLearn, lê a energia carregada e o SOC da bateria, avança o SUMO nesse intervalo e atualiza as próximas chegadas e partidas antes da devolução das observações.

1. Atribua a cada veículo e estação de carregamento do SUMO uma correspondência estável com um VE e um carregador do CityLearn, delegando a contabilização da energia de carregamento ao CityLearn e definindo potência nula nas estações nativas do SUMO.
2. Sincronize intervalos inteiros de controlo entre ambos os simuladores para que cada passo liquidado no CityLearn informe a decisão seguinte de estacionamento ou encaminhamento no SUMO.
3. Execute cada política no seu próprio episódio do SUMO sempre que as decisões de carregamento alterem o tráfego ou a escolha de estação, recorrendo ao [guia de Python para o TraCI no SUMO](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) para controlar a simulação em curso.
