# Modos de mobilidade dos VE

Versão em inglês: [../mobility_modes.md](../mobility_modes.md).

| Modo | Quando usar | Fluxo de dados |
|---|---|---|
| CSV de carregamento padrão | Usa um dataset do CityLearn ou pretende um benchmark com as chegadas e partidas existentes. | CSV de carregamento → CityLearn |
| Trajeto pré-gerado no SUMO | Pretende comparar políticas de carregamento com percursos e visitas a carregadores fixos. | Execução do SUMO → CSV de carregamento com energia de viagem → CityLearn |
| Acoplamento em tempo real com o SUMO | As decisões de carga ou descarga podem alterar um percurso, a duração de uma paragem ou a escolha de carregador. | SUMO ⇄ fornecedor de mobilidade ⇄ CityLearn |

## CSV de carregamento padrão

1. Indique o ficheiro de horários de cada carregador na entrada `charger_simulation` do esquema.
2. Crie o ambiente com `CityLearnEnv("schema.json")` e execute uma política com os métodos habituais de reinicialização e avanço.

O horário fornece os estados dos carregadores, os identificadores dos VE, os tempos de partida e as referências de SOC à chegada. Consulte as [colunas da simulação de carregadores](dataset_reference.md#colunas-da-simulação-de-carregadores).

## Trajeto pré-gerado no SUMO

1. Execute o SUMO uma vez com dispositivos de bateria nos VE e potência de carregamento nula nas estações registadas, guardando os ficheiros de saída das paragens e das baterias conforme descrito no [guia do modelo elétrico do SUMO](https://sumo.dlr.de/docs/Models/Electric.html).
2. Faça corresponder os identificadores dos VE e dos carregadores ao esquema do CityLearn, converta cada visita em linhas ligadas na grelha temporal do CityLearn e registe a energia líquida da viagem em `electric_vehicle_trip_energy_kwh` na primeira linha ligada de cada sessão como carga da bateria à partida menos carga à chegada em `kWh` (partindo da carga inicial configurada na primeira viagem no passo zero do dataset).
3. Registe o SOC de referência à chegada nos campos habituais de SOC para que episódios independentes a meio do ano iniciem a primeira visita de cada veículo a partir de uma referência neutra, apontando depois `charger_simulation` para o CSV resultante e executando `CityLearnEnv("schema.json")` com cada política.

O CityLearn aplica a energia de viagem com sinal à carga simulada na bateria de cada política no momento da chegada, mantendo o horário de mobilidade fixo entre políticas. Quando uma política deixa um VE com menos energia armazenada do que a viagem seguinte exige, o SOC à chegada fica limitado a `0.0` enquanto `district_ev_energy_accounting_unserved_trip_energy_kwh` e `district_ev_energy_accounting_depleted_trips_count` quantificam a energia de viagem não servida e o número de chegadas esgotadas. Como uma decisão anterior pode tornar um objetivo posterior inatingível a partir do SOC efetivo à chegada, reporte `ev_departure_audit_*_service_observed_ratio` sobre todas as partidas juntamente com `ev_departure_audit_*_service_feasible_ratio` ([referência de KPIs](kpis_reference.md#veículos-elétricos)).

## Acoplamento em tempo real com o SUMO

O acoplamento em tempo real liga o CityLearn a um simulador de tráfego em execução quando as decisões de carga ou despacho V2G alteram o percurso, a duração do estacionamento ou a escolha de estação durante o episódio. Num ciclo externo de co-simulação, a camada de acoplamento inicia o SUMO em `reset()` para comunicar os veículos inicialmente estacionados e, em cada `step()` do CityLearn, lê a energia carregada e o SOC da bateria, avança o SUMO nesse intervalo e atualiza as próximas chegadas e partidas antes da devolução das observações.

1. Atribua a cada veículo e estação de carregamento do SUMO uma correspondência estável com um VE e um carregador do CityLearn, delegando a contabilização da energia de carregamento ao CityLearn e definindo potência nula nas estações nativas do SUMO.
2. Sincronize intervalos inteiros de controlo entre ambos os simuladores para que cada passo liquidado no CityLearn informe a decisão seguinte de estacionamento ou encaminhamento no SUMO.
3. Execute cada política no seu próprio episódio do SUMO sempre que as decisões de carregamento alterem o tráfego ou a escolha de estação, recorrendo ao [guia de Python para o TraCI no SUMO](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) para controlar a simulação em curso.
