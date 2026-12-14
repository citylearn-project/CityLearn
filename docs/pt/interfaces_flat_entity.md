# Interfaces flat e entity

O CityLearn suporta dois contratos de I/O: `flat` para fluxos de trabalho clássicos de RL ao estilo Gymnasium e `entity` para ORL, GraphRL, Transformers e topologia dinâmica.

Versão em inglês: [../interfaces_flat_entity.md](../interfaces_flat_entity.md).

## Comparação rápida

| Tema | Flat | Entity |
|---|---|---|
| Observação | Lista de vetores por edifício ou um vetor central único. | Dicionário com tabelas de entidades e arestas relacionais. |
| Ação | Lista/array ordenada por `env.action_names`. | Dicionário com tabelas de ações ou um mapa indexado por ID. |
| Mais adequado para | RBC, MARL, wrappers, fluxos de trabalho ao estilo SB3. | GNN, transformers, redes com entrada/saída dinâmica. |
| Topologia dinâmica | Não suportada. | Suportada. |
| Um agente por membro | `CityLearnParallelEnv`: um vetor por edifício. | `CityLearnParallelEnv`: as linhas de cada membro. |
| IDs estáveis | Implícitos na ordem do vetor. | Explícitos em `env.entity_specs`. |
| Relação VE/carregador | Nomes flat expandidos. | Tabelas separadas mais as arestas `charger_to_ev_*`. |

## Modo flat

```python
env = CityLearnEnv(schema, interface="flat")
```

Os wrappers de `citylearn.wrappers` (normalização, discretização, Stable
Baselines3 e RLlib) leem e devolvem estes vetores flat, por isso precisam de
`interface="flat"` e lançam um `ValueError` num ambiente entity. Os datasets
`pt_rec_*`, trifásicos, de resposta à procura e de robustez usam por omissão a
interface entity: passe `interface="flat"` para os usar com os wrappers. A
topologia dinâmica e a resposta à procura precisam da interface entity, por isso
os wrappers não podem ser usados com elas.

O `CityLearnEnv` tem um agente central: as observações são concatenadas num único vetor:

```python
observations = [[all_active_features_for_all_buildings]]
```

As `shared_observations` são incluídas uma só vez no vetor central, para evitar repetir as features de meteorologia, preço e calendário.

O `CityLearnParallelEnv`, o ambiente multiagente, mantém um vetor por edifício na
sua simulação, `env.simulation`, e devolve-os indexados pelo nome do edifício:

```python
observations = [
    [building_1_feature_1, building_1_feature_2],
    [building_2_feature_1, building_2_feature_2],
]  # env.simulation.observations
observations = {
    "Building_1": array([building_1_feature_1, building_1_feature_2]),
    "Building_2": array([building_2_feature_1, building_2_feature_2]),
}  # devolvidas por CityLearnParallelEnv.reset() e step()
```

As ações flat da simulação por edifício seguem a mesma convenção:

```python
actions = [
    [building_1_action_1, building_1_action_2],
    [building_2_action_1, building_2_action_2],
]
```

A ordem exata está disponível em:

```python
env.observation_names
env.action_names
```

`env.observation_space` segue `env.observation_names` posição a posição. Cada edifício lista primeiro
as suas observações ao nível do edifício, na ordem de `active_observations`, e depois as observações
dos seus carregadores de VE, aparelhos diferíveis e escadas rolantes, agrupadas por equipamento
(`Building.flat_observation_order`). Normalize por posição com `observation_space.low` e `high`,
ou por nome com `observation_names`; ambos dão os mesmos limites.

## Temporalidade Causal das Observações (`flat` e `entity`)

Tanto a interface `flat` como a interface `entity` aplicam a mesma fronteira causal estrita em `t - 1` em cada passo de decisão `t`:

- **Intervalo liquidado `t - 1` (emitindo `0.0` em `t = 0`, antes de qualquer intervalo ser executado, com `meta["endogenous_time_step"] == -1` em `t = 0`):** `non_shiftable_load`, `solar_generation`, `load_power_kw` (carga elétrica total liquidada do edifício: AVAC + AQS + não deslocável + diferíveis + escadas rolantes + carregamento positivo por carregador de VE, excluindo BESS e descarga V2G), `pv_power_kw`, `pv.generation_*`, `net_power_kw`, consumos dos equipamentos, `cooling_demand`, `heating_demand`, `dhw_demand`, meteorologia realizada (`outdoor_dry_bulb_temperature`, `outdoor_relative_humidity`, `diffuse_solar_irradiance`, `direct_solar_irradiance`), `carbon_intensity` realizada, eficiências (COP) de bombas de calor, `entity_action_feedback` e margens do serviço elétrico (em `t = 0`, as margens partem dos limites declarados do edifício e das fases sem ler a carga nem o FV do passo `0`). As séries contrafactuais `*_without_control` são excluídas das fontes de observação e nunca são expostas aos agentes.
- **Conhecido no instante de decisão `t`:** calendário e relógio (com feriado `day_type == 8` mapeado para o ângulo cíclico de domingo e `is_weekend = 1.0`, alinhando as fases cíclicas entre `flat` e `entity` sem desfasamento de 1 hora; em `entity_temporal_derived`, `hour_sin`/`hour_cos` usam a hora fracionária do dia `hour + minutes / 60 + seconds / 3600`, enquanto o wrapper de normalização periódica flat codifica a `hour` inteira), SOC atual da bateria e dos VE, VE atualmente ligado e pedido de sessão declarado, preços de eletricidade publicados (`electricity_pricing` e `electricity_pricing_predicted_*`), previsões meteorológicas publicadas (`*_predicted_*`), `indoor_dry_bulb_temperature` e set-points, `comfort_band`, `occupant_count`, `power_outage` ativo, pedido ativo de resposta à procura, falhas de robustez ativas (sem o `end_time_step` futuro) e ciclos diferíveis anunciados (`t >= announced_time_step`, por omissão `earliest_start_time_step`).
- **`deferrable_appliance.can_start`:** verifica a janela de escalonamento, a falha de energia ativa (durante uma falha, verificando o FV local causal mais o apoio prospetivo de BESS/V2B) e a margem liquidada em `t - 1` (ou os limites declarados em `t = 0`), sem ler a carga nem o FV do passo `t`.
- **Políticas nativas BAU e RBC:** `BusinessAsUsualAgent`, `RBCBasicPolicy`, `RBCSmartPolicy` e `RBCCommunityPolicy` (bem como a referência BAU nativa de `evaluate_v2()`) operam exatamente sobre as mesmas observações causais em `t - 1`.
- **Exportação FV ligada à rede e corte de produção:** o corte automático da produção fotovoltaica pelo inversor (`pv_curtailment > 0`) ocorre apenas durante cortes de energia em modo ilhado (`power_outage == 1`), enquanto a exportação fotovoltaica ligada à rede acima de `export_kw` é registada como excedência de exportação do serviço elétrico sem corte automático do inversor.

## Modo entity

```python
env = CityLearnEnv(schema, interface="entity")
```

A topologia dinâmica exige o modo entity:

```python
env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic")
```

As observações entity têm esta estrutura:

```python
{
  "tables": {
    "district": np.ndarray,
    "building": np.ndarray,
    "charger": np.ndarray,
    "ev": np.ndarray,
    "storage": np.ndarray,
    "pv": np.ndarray,
    "deferrable_appliance": np.ndarray
  },
  "edges": {
    "district_to_building": np.ndarray,
    "building_to_charger": np.ndarray,
    "building_to_storage": np.ndarray,
    "building_to_pv": np.ndarray,
    "building_to_deferrable_appliance": np.ndarray,
    "charger_to_ev_connected": np.ndarray,
    "charger_to_ev_connected_mask": np.ndarray,
    "charger_to_ev_incoming": np.ndarray,          # apenas quando o dataset tem state == 2 e observações incoming ativas
    "charger_to_ev_incoming_mask": np.ndarray      # apenas quando o dataset tem state == 2 e observações incoming ativas
  },
  "meta": {
    "time_step": int,
    "endogenous_time_step": int,
    "seconds_per_time_step": float,
    "spec_version": "entity_v1",
    "temporal_semantics": {
      "decision_time_inputs": "t",
      "realized_measurements": "t_minus_1_settled",
      "initial_realized_value": 0.0,
      "exogenous": "t_decision_inputs_and_t_minus_1_realized",
      "endogenous": "t_minus_1_settled",
      "event_boundary": "events_at_k_apply_after_transition_k_minus_1_to_k_before_observation_k"
    },
    "forecast_config": { ... },                    # método ativo de previsões derivadas, arranque a frio e fonte de preços
    "topology_version": int,
    "demand_response": { ... },                    # apenas quando demand_response está ativo
    "robustness": { ... },                         # apenas quando robustness ou entity_robustness está ativo (omitido em hidden_faults)
    "runtime_status": {                            # apenas quando robustness ou entity_robustness está ativo (omitido em hidden_faults)
      "version": "runtime_status_v1",
      "emits_health_state": false,
      "active_events": [],
      "asset_connections": [],
      "asset_availability": [],
      "sensor_channels": [],
      "actuator_channels": [],
      "communication_links": [],
      "value_quality": []
    }
  }
}
```

`env.observation_space` declara as três chaves. `meta` é um `EntityMetaSpace`: aceita qualquer
mapeamento com `time_step`, `endogenous_time_step`, `seconds_per_time_step` e `spec_version`, pelo que
`observation_space.contains(observations)` se verifica. Transporta contexto, não features, e não é
achatável (flattenable); passe a uma rede apenas `tables` e `edges`.

`runtime_status_v1` reporta factos do simulador, e não uma classificação de
saúde para uma política de RL. `fault_mode` é preservado como a causa original.
Em particular, um evento `stuck` não é rotulado automaticamente como
desatualizado (stale): o consumidor tem de derivar esse estado a partir da
atualidade, duração, tipo semântico e criticidade.

A ligação dos ativos, a disponibilidade dos ativos, o estado dos canais de
sensores, o estado dos canais de atuadores e o estado da comunicação
comunidade/nuvem são partes independentes do contrato. Um VE normalmente
desligado não é um carregador avariado.

## Limites das observações

`observation_space` declara um `low` e um `high` para cada observação, nas duas
interfaces. O ambiente não limita as observações a estes limites, pelo que uma
observação pode ficar fora de `observation_space`, e `observation_space.contains()`
e verificações como o `check_env` do Stable Baselines3 podem então assinalá-lo
([#357](https://github.com/citylearn-project/CityLearn/issues/357)).
O `NormalizedObservationWrapper` também não limita: aplica
`(x - low) / (high - low)`, pelo que as suas saídas podem sair de [0, 1]. Para
manter as observações dentro do espaço, acrescente o `ClippedObservationWrapper`
(interface flat):

```python
from citylearn.wrappers import ClippedObservationWrapper, NormalizedObservationWrapper

env = NormalizedObservationWrapper(ClippedObservationWrapper(env))
```

Nota sobre o `PassiveEnvChecker` do Gymnasium e o `check_env` do Stable Baselines3: um `CityLearnEnv(interface="flat")` direto expõe `observation_space: List[gymnasium.spaces.Box]` (um `Box` por agente, uma lista Python em vez de um único `gymnasium.Space`), pelo que correr `PassiveEnvChecker` ou `check_env` do SB3 num ambiente flat requer envolvê-lo com `StableBaselines3Wrapper` (combinado com `ClippedObservationWrapper` quando as observações térmicas podem sair dos limites estimados). Pelo contrário, `CityLearnEnv(interface="entity")` expõe um único `gymnasium.spaces.Dict` e passa diretamente no `PassiveEnvChecker`.

Onde o modelo não tem um limite rígido, os limites são estimativas que
`Building.estimate_observation_space_limits` calcula a partir das séries do
dataset na janela de simulação. Para as observações térmicas:

| Observação | Limite |
|---|---|
| `indoor_dry_bulb_temperature` | Intervalo da coluna `indoor_dry_bulb_temperature` do dataset, alargado de `maximum_temperature_delta` (20 °C por omissão) de cada lado. |
| `indoor_dry_bulb_temperature_heating_delta`, `indoor_dry_bulb_temperature_cooling_delta` | Fixo em ±`maximum_temperature_delta`, [−20, 20] por omissão. |
| Set points de aquecimento e de arrefecimento | Intervalo do horário do dataset. Nos edifícios com interação dos ocupantes, com a física da versão 2, alargado a `set_point_limits` (15–30 °C por omissão); os ocupantes nunca levam o set point para além desses limites, pelo que estes limites são exatos. |

As energias dos aparelhos diferíveis são limitadas pelas definições dos ciclos
dos aparelhos: `cycle_energy_kwh` e `remaining_energy_kwh` por [0, a maior
energia de ciclo dos aparelhos do edifício], e `current_step_energy_kwh` por
[0, a maior energia por passo dos seus perfis de ciclo]. Nenhum ciclo pode
indicar mais, pelo que estes limites valem com qualquer controlador (o CityLearn
3.6.0 usava o limite provisório [-1, 1e6]). A tabela
entity `deferrable_appliance` limita as três por [0, a maior energia de ciclo da
comunidade, pelo menos 1 kWh].

Cada limite é depois alargado de `observation_space_limit_delta` (0 por omissão).

A temperatura interior dos edifícios LSTM depende da forma como o AVAC é usado,
pelo que ficar dentro destas estimativas depende do controlador. Nos dois bairros
do Quebec (20 edifícios, passos 0–2159):

| Controlador | Temperatura interior | Delta de aquecimento | Set point |
|---|---|---|---|
| AVAC à procura do dataset: `BusinessAsUsualAgent` (predefinição), `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` | dentro, 17,0–26,5 °C face a [−1,1; 42,4] | dentro | dentro |
| AVAC sem funcionar: o BAU e as referências baseadas em regras com `hvac='off'`, `ZeroActionAgent` | abaixo de `low` em 38% dos passos-edifício, até 22,6 °C | abaixo de `low` em 89% dos passos-edifício, até 31,6 °C | dentro |
| Ações aleatórias | acima de `high` em 7% dos passos-edifício, até 20,7 °C | acima de `high` em 19% dos passos-edifício, até 27,3 °C | dentro |

Sem aquecimento, a temperatura interior desce em direção à temperatura exterior,
que neste período chega a −32,5 °C, pelo que o excesso fica do lado frio. As
ações aleatórias podem aquecer um edifício muito para além de qualquer valor do
dataset, pelo que o seu excesso fica do lado quente. Depois da normalização, a
temperatura interior de um edifício do Quebec sem aquecimento chega a cerca de
−0,47, e o seu delta de aquecimento a cerca de −0,79.

Os KPIs, as recompensas, o `evaluate()` e o `evaluate_v2()` leem o estado dos
edifícios, não o vetor de observações, pelo que não dependem destes limites. Os
datasets sem ações de AVAC não são afetados: num episódio completo em
`citylearn_challenge_2022_phase_all_plus_evs` e `pt_rec_4`, com o BAU, o
`RBCSmartPolicy` e ações aleatórias, nenhuma observação sai do espaço mais do que
o arredondamento a float32.

## `entity_specs`

`env.entity_specs` é o schema legível por máquina das tabelas, colunas, IDs, unidades, bundles e arestas:

```python
specs = env.entity_specs
building_features = specs["tables"]["building"]["features"]
charger_ids = specs["tables"]["charger"]["ids"]
charger_units = specs["tables"]["charger"]["units"]
```

| Campo | Conteúdo |
|---|---|
| `ids` | IDs canónicos estáveis das linhas. |
| `features` | Nomes das colunas. |
| `units` | Unidades físicas explícitas do mapa canónico de unidades. |
| `feature_metadata` | Unidade, bundle e indicador legacy por feature. |
| `sentinels` | Convenções explícitas de sentinela (`unavailable: -1.0`, `unlimited_headroom_kw: 1e6`, `masked_contract_value: -9999.0`, `zero_physical: 0.0`). |
| `actions` | IDs, colunas e unidades das tabelas de ações. |
| `edges` | Metadados das tabelas de origem/destino. |
| `topology` | IDs ativos, ciclo de vida e versão da topologia. |
| `temporal_semantics` | Contrato de entradas no instante de decisão (`t`), valores liquidados (`t - 1`) e `event_boundary`. |
| `runtime_status_contract` | Vocabulário de estado, valores predefinidos esparsos e a fronteira explícita sem estado de saúde. |
| `action_execution_contract` | Fases da ação: pedida, depois do canal, limitada e aplicada. |

## Semântica temporal

| Campo | Significado |
|---|---|
| Entradas no instante de decisão | Lidas no passo `t`. Exemplos: calendário, SOC atual, preços publicados, previsões meteorológicas, cortes de energia ativos e ciclos diferíveis anunciados. |
| Observações realizadas e endógenas | Lidas em `t - 1`, já liquidado (`0.0` em `t = 0`, com `meta["endogenous_time_step"] == -1` em `t = 0`). Exemplos: carga, FV, meteorologia, carbono, consumo e feedback de ações anteriores. |
| Observação terminal | A mesma regra no `t` final: features de decisão e calendário da última linha de dados, realizadas e endógenas do último intervalo executado. As séries dos edifícios continuam a conter apenas intervalos executados. `DeferrableAppliance` e `Escalator` avaliam vistas terminais só de leitura de ciclo de vida/exógenas em `obs_T` (`include_all=False`) sem alterar o estado do episódio nem os KPIs, enquanto os estados dos carregadores ficam no último intervalo executado. |
| Eventos de topologia | Os eventos em `k` são aplicados depois do intervalo `k-1` e antes da associação dos VE e da observação em `k`. |

## Bundles entity

| Bundle | Predefinição | Tabelas | Finalidade |
|---|---:|---|---|
| `entity_base` | sempre ativo | charger, storage, pv, deferrable_appliance | Features estáticas, FV e de serviço essenciais. |
| `entity_core_electrical` | desativado | building, charger, ev, storage | Potências canónicas em kW, eficiência, margens e descritores de flexibilidade. |
| `entity_community_operational` | desativado | district | Agregados comunitários em kW, margens, contagens e versão da topologia. |
| `entity_forecasts_existing` | desativado | district | Previsões já presentes no dataset. |
| `entity_forecasts_derived` | desativado | district, building | Previsões pontuais compactas de preço, carga, FV e procura líquida em horizontes `>= seconds_per_time_step` (configuradas em `derived_forecasts`: `load_pv_method` usa por omissão `"daily_persistence"` causal, enquanto `price_source` usa por omissão `"known_future_market_input"`, salvo configuração para `publication_aware_day_ahead_market_input` ou `daily_persistence`). |
| `entity_temporal_derived` | desativado | district, building | Médias móveis de 3 passos da energia líquida (`district` e `building`) e features cíclicas de calendário (apenas em `district`; `hour_sin`/`hour_cos` usam a hora fracionária do dia `hour + minutes / 60 + seconds / 3600`, e `day_type == 8` mapeia para domingo com `is_weekend = 1.0`). |
| `entity_action_feedback` | desativado | charger, storage, deferrable_appliance | Feedback das ações pedidas, limitadas e aplicadas, com flags do motivo do corte. |
| `entity_demand_response` | desativado | district | Campos do pedido ativo de resposta à procura, baseline congelada (`dr_baseline_power_kw`, `0.0` quando inativo ou inválido) com flag explícita `dr_baseline_valid`, e entrega/falta do passo anterior. |
| `entity_robustness` | desativado | district | Estado ativo de robustez e contadores de corrupção do passo anterior. |

## Ações entity

Payload por tabelas recomendado:

```python
actions = {
    "tables": {
        "building": building_action_array,
        "charger": charger_action_array,
        "deferrable_appliance": deferrable_action_array
    }
}
```

Também são suportadas substituições indexadas por ID:

```python
actions = {
    "map": {
        "building:Building_1": {"electrical_storage": 0.2},
        "charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.5},
        "deferrable_appliance:Building_1/deferrable_appliance_1": {"start": 1.0}
    }
}
```

Cada chave tem a forma `<tipo>:<id>`. `<tipo>` é `building`, `charger` ou `deferrable_appliance`,
e `<id>` é um dos IDs listados em `env.entity_specs["actions"][<tipo>]["ids"]`: o nome do edifício
para edifícios, e `<edifício>/<equipamento>` para carregadores e equipamentos diferíveis (repare na
`/`). O exemplo usa os IDs do `Building_1` em `citylearn_challenge_2022_phase_all_plus_evs`. Use estes
IDs com prefixo para integrações robustas com GraphRL e Transformers.

Depois de um passo em modo entity, `info["entity_action_execution"]` contém
entradas por ID estável para ações de edifício, carregador, aparelho diferível e
escadas rolantes (`escalator_actions`), registando o comando pedido, o valor
depois das perturbações do canal, o valor limitado pelo equipamento, a potência
fisicamente aplicada quando observável, e os `limitation_reasons` da camada de
equipamento (incluindo `actuator_channel_modified` quando falhas no canal de
robustez alteram o comando). As quantidades indisponíveis são `None`.
`info["topology_events_applied"]` identifica os eventos aplicados antes da
observação devolvida.

## Um agente por membro (`CityLearnParallelEnv`)

O `CityLearnEnv` tem um agente central que lê as tabelas de entidades do distrito e age sobre todas
elas. O `CityLearnParallelEnv` tem um agente por membro da comunidade (edifício ou habitação), cujo
ID é o nome do edifício. Os equipamentos, como carregadores, VE, baterias e eletrodomésticos
adiáveis, não são agentes: são linhas nas tabelas do seu membro.

```python
from citylearn import CityLearnParallelEnv

env = CityLearnParallelEnv("pt_rec_4", interface="entity")
observations, infos = env.reset()
observations["Member_001"]
# {"district": array (1, F), "building": array (1, F), "active": array (1,),
#  "charger": array (1, F), "charger_mask": array (1,),
#  "connected_ev": array (1, F), "connected_ev_mask": array (1,),
#  "incoming_ev": array (1, F), "incoming_ev_mask": array (1,),
#  "storage": ..., "storage_mask": ..., "pv": ..., "pv_mask": ...}
env.entity_slots("Member_001")
# {"charger": ["Member_001/CHG-M001-01"], "storage": ["Member_001/electrical_storage"], "pv": ["Member_001/pv"]}
```

A observação de um agente é um `gymnasium.spaces.Dict` de arrays `float32` com as colunas da tabela
de entidades com o mesmo nome em `env.simulation.entity_specs["tables"]`:

| Chave | Linhas |
|---|---|
| `district` | A linha do distrito, igual para todos os agentes: meteorologia, preços, calendário e totais da comunidade. |
| `building` | A linha do edifício do próprio membro. |
| `active` | 1 enquanto o membro está na comunidade, 0 caso contrário. |
| `charger`, `storage`, `pv`, `deferrable_appliance` | Uma linha por posição dos ativos desse tipo do membro. |
| `connected_ev`, `incoming_ev` | Uma linha por posição de carregador: o VE ligado a esse carregador, ou a chegar a ele (`incoming_ev` só quando o dataset tem dados de chegada). |
| `<tabela>_mask` | Um valor por posição: 1 se a posição tem uma entidade neste passo, 0 caso contrário. Uma linha mascarada é zeros. |

Um membro tem tantas posições quantos os ativos que pode ter durante o episódio: os ativos que tem
com topologia estática e, com topologia dinâmica, cada carregador e eletrodoméstico adiável com que
começa ou que recebe num evento de topologia, mais uma posição de bateria e uma de PV. Um ativo
mantém a sua posição durante o episódio, pelo que os espaços nunca mudam. `env.entity_slots(agent)`
dá o ID do ativo em cada posição. Uma tabela sem posições fica de fora, pelo que um membro sem
ativos observa só `district`, `building` e `active`. Os limites das observações são os da simulação para cada
entidade com topologia estática e ilimitados com topologia dinâmica, porque os ativos futuros não
são conhecidos; a interface de entidades não normaliza, por isso mantenha estatísticas por
variável.

A ação de um agente é um `Dict` com uma linha `building` e uma linha por posição de `charger` e de
`deferrable_appliance`, com as colunas de `env.simulation.entity_specs["actions"]`; as linhas das
posições vazias são ignoradas. Um agente também pode dar o seu vetor de ações flat, pela ordem de
`env.action_names[agent]`. Ambos chegam só aos equipamentos do próprio membro, com precisão total.

Com `topology_mode="dynamic"`, os membros entram e saem da comunidade durante o episódio. Os ativos
que entram e saem só alteram as máscaras do seu membro, e os KPIs e as séries do distrito mantêm o
histórico dos membros que saíram. Enquanto um membro não está na comunidade, porque ainda não
entrou ou porque saiu, a sua observação tem só a linha do distrito, com `active` e todas as máscaras
a 0. O argumento `departed_members` define o que mais os agentes veem; não altera a simulação nem
os KPIs:

| | `departed_members="mask"` (por omissão) | `departed_members="terminate"` |
|---|---|---|
| `env.agents` | Todos os membros que podem participar no episódio, durante todo o episódio, como `env.possible_agents`. | Os membros que estão na comunidade. |
| Um membro que sai | Continua a ser um agente, com `active` a 0, recompensa 0 e a ação ignorada (pode ficar de fora). | Recebe `terminations[agent] = True` no passo que o remove e sai de `env.agents`. |
| Um membro que entra | O seu `active` passa a 1. | Está em `env.agents` a partir do passo que o adiciona, com a primeira observação e uma recompensa de 0. |
| Um membro que volta | O mesmo ID de agente, com `active` de novo a 1. | Um agente novo por estadia: `Building_3`, depois `Building_3#2`, `Building_3#3`... |
| `terminations`, `truncations` | `False` até ao fim do episódio. | Como acima; `truncations` a `True` para todos os agentes no fim. |
| Indicado para | Bibliotecas com um conjunto fixo de agentes, como o EPyMARL ou o BenchMARL. | Bibliotecas cujos agentes podem terminar e aparecer durante um episódio, como o RLlib. |

Com `"terminate"`, as estadias contam-se no período de simulação (de `simulation_start_time_step` a
`simulation_end_time_step`), pelo que uma estadia tem o mesmo ID em todos os episódios, e
`env.possible_agents` tem todas as estadias que os eventos de topologia permitem. A informação de
cada agente tem o nome do membro, `infos[agent]["member_id"]`, e a estadia, `infos[agent]["stint"]`,
para partilhar uma política entre estadias. Uma estadia tem os espaços do seu membro.

Os wrappers de vetores flat de `citylearn.wrappers` precisam da interface flat; o
`RLlibMultiAgentEnv` e os agentes de `citylearn.agents.baseline` funcionam com as duas. O
`RLlibMultiAgentEnv` usa `departed_members="terminate"`, exceto se os seus `env_kwargs` definirem
outro valor. Com as mesmas
ações, uma execução dá a mesma simulação, as mesmas recompensas e os mesmos KPIs que o modo
descentralizado de entidades do CityLearn 3.x.

## Orientações para a topologia dinâmica

Em cada `reset()` com topologia dinâmica, o ambiente restaura primeiro o conjunto de membros e a
composição estrutural de ativos carregados do schema e depois aplica os eventos agendados para o
passo `0`. Os carregadores, aparelhos diferíveis, sistemas FV, armazenamento elétrico e membros
clonados em execução que tenham sido adicionados ou removidos não passam, por isso, para o episódio
seguinte. Reutilizar um ambiente em vários episódios de treino tem a mesma cronologia de eventos de
topologia que recriar o ambiente em cada episódio.

Quando uma bateria estacionária é adicionada ou recolocada em serviço, o SOC
inicial configurado define o stock de abertura. Um SOC inicial abaixo da
reserva de descarga mantém esse valor. A bateria pode carregar de imediato e
pode descarregar quando o seu SOC ultrapassar a reserva.

| Elemento | Orientação para o agente |
|---|---|
| `topology_version` | Volte a ler `entity_specs` quando mudar. |
| Máscaras de VE | Use `charger_to_ev_connected_mask` e `charger_to_ev_incoming_mask`. |
| Estatísticas acumuladas | Mantenha as estatísticas por feature, não por linha fixa. |
| Ativos removidos | Ignore os IDs que desaparecem de `active_ids`. |
| Ativos adicionados | Inicialize a memória/estado oculto do modelo para os novos IDs. |

Os IDs dos VE identificam os veículos independentemente dos seus carregadores.
Remover o último carregador que referencia um VE suspende a sua participação
na comunidade. O mesmo VE continua sujeito à perda em standby e ao modelo de
mobilidade fora da comunidade com semente enquanto está suspenso, sem
carregamento a partir da comunidade. Reinstalar um carregador traz de volta
esse VE com o SOC entretanto alterado. Um SOC de chegada válido do dataset é
um ajuste externo. Um VE do catálogo ativado pela primeira vez a meio do
episódio começa no SOC inicial configurado, e o seu stock de abertura entra na
contabilidade de energia quando se liga. O VE pode ligar-se a um carregador de
cada vez. As métricas de partida começam uma ligação induzida pela topologia
no SOC de abertura observado e contam as oportunidades de carregamento a
partir dessa ligação; as simulações de viabilidade de partida dos VE avaliam
cada sessão de carregador de forma independente (simulação por carregador, sem
viabilidade conjunta multi-VE, e bilateral para `within_tolerance`; ver
[Auditoria das partidas dos VE](kpis_reference.md#auditoria-das-partidas-dos-ve)). As exportações dos carregadores mostram a ligação que
efetivamente ocorreu. Um veículo a chegar aparece como incoming até se ligar.
