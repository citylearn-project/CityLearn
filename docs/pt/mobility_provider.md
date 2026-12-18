# Fornecedores externos de mobilidade

Versão em inglês: [../mobility_provider.md](../mobility_provider.md).

Um fornecedor de mobilidade permite que um simulador como o SUMO decida onde e quando estacionam os veículos elétricos (VE). O CityLearn calcula a energia de carga e descarga de cada intervalo. O fornecedor pode usar a energia e o estado de carga (SOC) resultantes na decisão seguinte sobre o percurso ou o estacionamento. Os [modos de mobilidade dos VE](mobility_modes.md) comparam este acoplamento em tempo real com os horários de carregamento e os trajetos pré-gerados no SUMO.

## Configuração

Por omissão, o CityLearn lê o ficheiro de horários do carregador. Numa topologia estática, defina `"charger_simulation": {"source": "external"}` em cada carregador controlado pelo fornecedor. Atribua um identificador único a cada carregador e um nome em `electric_vehicles_def` a cada veículo. Defina `"external": true` nos veículos cujo SOC de condução é controlado pelo fornecedor. O CityLearn aplica o carregamento e as perdas em repouso a esses veículos e omite a variação aleatória do SOC de condução. Um veículo cujo horário de carregamento reproduz energia de viagem fixa (`electric_vehicle_trip_energy_kwh`) segue esse horário, pelo que o fornecedor não o pode ligar, anunciar nem definir o seu SOC. Com `topology_mode="dynamic"`, o CityLearn rejeita carregadores externos, veículos externos e um fornecedor.

Implemente `citylearn.mobility.MobilityProvider` e atribua o objeto de integração a `env.mobility_provider` antes de chamar `env.reset()`. Passar `mobility_provider` ao construtor de `CityLearnEnv` também chama o fornecedor durante a reinicialização do construtor.

## Passo de controlo

| Método | Quando é chamado |
|---|---|
| `reset(env)` | Depois de o CityLearn reiniciar os edifícios e os VE e antes de associar os carregadores no passo 0. |
| `update(env, time_step)` | Depois de o CityLearn calcular a energia do intervalo anterior e antes de associar os carregadores e gerar as observações do novo intervalo. |
| `finalize(env)` | Opcional. Lê a energia e o SOC do último intervalo após a transição terminal. |

Os dois primeiros métodos podem escrever através de `env.mobility`. O método terminal tem acesso de leitura. `step_many()` segue o mesmo ciclo que os passos individuais.

## Estado do carregador e resultados

| Método | Efeito |
|---|---|
| `connect(charger_id, ev_id, ...)` | Liga um veículo a um carregador. |
| `incoming(charger_id, ev_id, arrival_steps=..., soc_on_arrival=...)` | Indica uma chegada prevista. Se o VE estava ligado ao carregador, a sessão termina. |
| `away(charger_id)` | Liberta o carregador. Use-o antes de ligar o seu VE a outro carregador. |
| `set_vehicle_soc(ev_id, soc)` | Define o SOC de um veículo entre sessões de carregamento. |
| `vehicle_soc(ev_id)` | Lê o SOC da bateria no momento da chamada como uma fração entre 0 e 1. |
| `charger_energy_kwh(charger_id)` | Lê a energia CA com sinal do último intervalo terminado. Valores positivos correspondem a carregamento. |
| `charger_power_kw(charger_id)` | Lê a potência CA média durante o último intervalo terminado do CityLearn. |

Uma ligação mantém-se até que o fornecedor a liberte ou substitua. As contagens até à chegada e à partida diminuem até zero. O fornecedor controla quando o veículo se desliga. O fornecedor não escreve nenhuma linha na transição terminal, pelo que os KPIs contam como partida uma sessão ainda ligada no último passo de controlo quando a sua contagem até à partida é 1 ou menos, em qualquer divisão de episódios e com ou sem `ev_soc_carryover`. As propriedades `external_charger_ids`, `external_vehicle_ids` e `vehicle_ids` enumeram os identificadores conhecidos.

No início de uma sessão, `connect(..., soc=...)` pode indicar o SOC de chegada. Se este for omitido, o CityLearn usa o SOC atual do veículo. `departure_steps` e `required_soc` definem a previsão de partida e o SOC pretendido. A `Battery` do veículo determina os limites físicos do SOC. O argumento opcional `session_id` distingue sessões consecutivas no mesmo veículo e carregador. As previsões e os objetivos de SOC desconhecidos usam `-1.0`.

O controlador recebe as observações habituais dos carregadores após a associação. Na interface de entidades, o SOC de um veículo é visível enquanto está ligado. O fornecedor pode ler o SOC de um veículo afastado. Em `update`, `vehicle_soc()` devolve o SOC após o carregamento e as perdas em repouso do intervalo terminado. A um veículo que não é externo nem foi escrito nessa chamada, o CityLearn aplica a variação aleatória do SOC de condução depois da chamada.

## Avaliação

A referência business-as-usual do CityLearn repete as ligações observadas e aplica as variações de SOC registadas pelo fornecedor ao seu próprio histórico de carga. Esta comparação fixa a mobilidade observada. Para avaliar como outra política de carregamento afeta os percursos ou o estacionamento, execute um episódio separado em tempo real no SUMO com essa política.

Os dados de comparação exportados registam a classe do fornecedor e os identificadores dos carregadores e veículos externos. Também registam que a referência business-as-usual repete a mobilidade observada. Um fornecedor pode definir `comparison_identity()`, que devolve dados JSON que identificam as suas entradas de mobilidade, por exemplo um hash da configuração do SUMO e a semente. Os dados de comparação registam esse valor, e `compare_manifests` não emparelha execuções cujos fornecedores indicam identidades diferentes. Sem este método, `compare_manifests` indica `mobility_provider_identity` como evidência em falta e classifica a comparação como `unknown`.

## Amostragem das ligações

O fornecedor indica um estado de ligação para cada intervalo de controlo do CityLearn. Use um passo que corresponda à cadência dos dados dos edifícios. O CityLearn aceita dados com intervalos de 15 segundos. Com potência fixa, amostrar uma paragem isolada no início de cada intervalo de 15 segundos pode alterar a energia total em menos do que a energia de um intervalo. A 11 kW, isso corresponde a 0,046 kWh. Uma paragem pode ocorrer inteiramente entre duas amostras.

## Exemplo opcional com TraCI

Instale o SUMO, coloque o executável em `PATH` e instale o pacote Python `traci`. Configure o CityLearn com um carregador externo chamado `charger_1_1` e um veículo chamado `EV_1`. No cenário do SUMO, defina uma área de estacionamento chamada `home` e um veículo com o mesmo identificador e uma paragem prevista nessa área. Use um passo do SUMO que divida o intervalo do CityLearn.

O fornecedor comunica a energia e o SOC de cada intervalo concluído no CityLearn, avança o SUMO até ao início do intervalo seguinte e consulta a área de estacionamento. Um estudo pode substituir `report` por uma função que atualize o percurso ou o plano de estacionamento do veículo no SUMO com base nesses valores.

```python
import traci

from citylearn.citylearn import CityLearnEnv


class SumoParking:
    def __init__(self, sumocfg, on_settled):
        self.sumocfg = sumocfg
        self.on_settled = on_settled
        self.connection = None

    def reset(self, env):
        self.close()
        traci.start(["sumo", "-c", self.sumocfg], label="citylearn")
        self.connection = traci.getConnection("citylearn")
        self.start_s = self.connection.simulation.getTime()
        self._publish(env)

    def update(self, env, time_step):
        self._settle_and_advance(env, time_step)
        self._publish(env)

    def finalize(self, env):
        self._settle_and_advance(env, env.time_step)

    def _settle_and_advance(self, env, time_step):
        self.on_settled(
            self.connection,
            env.mobility.vehicle_soc("EV_1"),
            env.mobility.charger_energy_kwh("charger_1_1"),
        )
        self.connection.simulationStep(self.start_s + time_step * env.seconds_per_time_step)

    def _publish(self, env):
        if "EV_1" in self.connection.parkingarea.getVehicleIDs("home"):
            env.mobility.connect("charger_1_1", "EV_1")
        else:
            env.mobility.away("charger_1_1")

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def report(connection, soc, ac_kwh):
    print(connection.simulation.getTime(), soc, ac_kwh)


env = CityLearnEnv("schema.json", central_agent=True, interface="flat")
provider = SumoParking("scenario.sumocfg", report)
env.mobility_provider = provider
try:
    env.reset()
    actions = [[float(name == "electric_vehicle_storage_charger_1_1") for name in env.action_names[0]]]
    while not env.terminated:
        env.step(actions)
finally:
    provider.close()
    env.close()
```
