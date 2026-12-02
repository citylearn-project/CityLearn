# Modos de mobilidade dos VE

[English version](../mobility_modes.md)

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

1. Execute o SUMO uma vez com dispositivos de bateria nos VE e potência de carregamento nula nas estações registadas. Guarde os ficheiros de saída das paragens e das baterias. O [guia do modelo elétrico do SUMO](https://sumo.dlr.de/docs/Models/Electric.html) descreve o registo.
2. Faça corresponder os identificadores dos VE e dos carregadores ao esquema do CityLearn. Converta cada visita em linhas ligadas na grelha temporal do CityLearn. Na primeira linha de cada sessão, registe a energia líquida da viagem em `electric_vehicle_trip_energy_kwh`. Calcule-a em kWh subtraindo a carga à chegada à carga à partida. A primeira viagem parte da carga inicial configurada.
3. Registe o SOC à chegada nos campos habituais de referência para permitir janelas de treino independentes. Indique o CSV resultante em `charger_simulation` e execute `CityLearnEnv("schema.json")` com cada política.

O CityLearn aplica a energia de viagem com sinal à carga que resulta da política. A mobilidade registada é fixa entre políticas. Apresente a proporção de todas as partidas que cumprem o SOC pretendido juntamente com qualquer proporção limitada às partidas viáveis a partir do respetivo SOC à chegada. Uma decisão anterior pode tornar um objetivo posterior inviável.

## Acoplamento em tempo real com o SUMO

O acoplamento em tempo real requer a interface de fornecedor de mobilidade. Na reinicialização, o fornecedor inicia o SUMO e comunica os veículos inicialmente estacionados. Em cada passo do CityLearn, o fornecedor lê a energia de carregamento contabilizada e o SOC da bateria, avança o SUMO e comunica as próximas chegadas e partidas antes de o CityLearn devolver as observações.

1. Faça corresponder cada veículo e estação do SUMO a um VE ou carregador do CityLearn. Atribua a contabilização da energia de carregamento ao CityLearn e defina uma potência nula para o carregamento nativo do SUMO nessas estações.
2. Sincronize o intervalo de controlo. Use o resultado de um intervalo contabilizado no CityLearn para informar a decisão seguinte de estacionamento ou encaminhamento no SUMO.
3. Execute cada política num episódio próprio do SUMO quando as suas decisões de carregamento afetam a mobilidade.

O [guia de Python para o TraCI no SUMO](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) descreve o controlo de uma simulação em execução.
