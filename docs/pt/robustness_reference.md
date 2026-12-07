# Referência de robustez

A robustez é opcional e definida pelo dataset. Se `schema["robustness"]["enabled"]` estiver ausente ou for `false`, o `CityLearnEnv` comporta-se como antes.

Versão em inglês: [../robustness_reference.md](../robustness_reference.md).

## Schema

```json
"robustness": {
  "enabled": true,
  "events_file": "robustness_events.csv",
  "random_seed": 0,
  "missing_replacement_value": -9999.0,
  "modules": {
    "observations": {"enabled": true},
    "forecasts": {"enabled": true},
    "actions": {"enabled": true},
    "assets": {"enabled": true}
  },
  "agent_observation_contract": {
    "mode": "known_faults",
    "features": {}
  }
}
```

`events_file` pode ser CSV ou Parquet e é resolvido a partir da raiz do dataset. `agent_observation_contract.mode` usa por omissão `"known_faults"` (o agente recebe `observations["meta"]["robustness"]` e `observations["meta"]["runtime_status"]` quando ativos). Em `"hidden_faults"` (apenas na interface entity), os metadados `robustness` e `runtime_status` são omitidos e todas as características entity não listadas em `agent_observation_contract.features` ficam mascaradas a `-9999.0` (ver [Referência do schema: Robustez](schema_reference.md#robustez)).

## Ficheiro de eventos

| Coluna | Significado |
|---|---|
| `event_id` | Identificador estável do evento, usado nos metadados e nas auditorias. |
| `module` | `observation`, `forecast`, `action` ou `asset`. |
| `target_type` | `district`, `building`, `storage`, `charger`, `ev`, `pv` ou `deferrable_appliance`. |
| `target_id` | ID/nome da entidade, ou `*` para os alvos compatíveis. |
| `target_feature` | Nome da variável/ação. Para ativos, use `telemetry`, `control` ou `both`. |
| `start_time_step`, `end_time_step` | Janela inclusiva de passos de tempo globais. |
| `mode` | Modo de perturbação específico do módulo. |
| `value`, `std`, `min_value`, `max_value` | Parâmetros opcionais do modo. |
| `replacement_value` | Valor sentinela para valores em falta/telemetria; por omissão, `missing_replacement_value`. |
| `delay_steps` | Horizonte de atraso da ação; por omissão, `1`. |

## Modos

| Módulo | Modos |
|---|---|
| observation/forecast | `missing`, `noise`, `bias`, `stuck`, `clip` |
| action | `dropout`, `noise`, `bias`, `stuck`, `delay`, `clip` |
| asset | `unavailable` |

A corrupção de observações e previsões afeta apenas o que o agente vê. As recompensas, os KPIs físicos e a liquidação da resposta à procura continuam a usar o estado real do simulador. Os eventos de ação e de controlo de ativos alteram a ação efetivamente aplicada, pelo que podem alterar a física e os KPIs normais.

Nos eventos `observation` nos modos `noise`, `bias` e `clip`, os canais com sentinela que reportam `UNAVAILABLE_SENTINEL` (`-1.0`) mantêm o valor `-1.0` inalterado para evitar que telemetria indisponível, como estados de VE desligados ou contagens regressivas de cargas diferíveis inativas, seja perturbada ou recortada para leituras físicas válidas. Os canais com sinal sem sentinela `-1.0` (incluindo `dr_baseline_power_kw`, cuja validade é reportada separadamente através de `dr_baseline_valid`) são perturbados normalmente mesmo quando o valor físico é `-1.0`. Os eventos explícitos `missing` de observação e `unavailable` de ativo continuam a substituir os canais com sentinela por `replacement_value`, enquanto o modo `stuck` fixa o valor ativo de forma limpa.

Nos eventos `action`, os modos `dropout` e `stuck` mantêm o último setpoint aplicado antes do início da falha (usando `0.0` apenas quando nenhum comando anterior foi aplicado no episódio), pelo que um carregador ou armazenamento afetado continua a operar no setpoint pré-falha e a ocupar os limites elétricos partilhados do local até a comunicação recuperar ou a proteção local intervir. Pelo contrário, os eventos `asset` no modo `unavailable` colocam o ativo físico fora de serviço e forçam a ação de controlo aplicada a `0.0`, prevalecendo sobre qualquer evento concorrente do canal de ação.

As políticas de referência em `citylearn.agents.baseline` leem observações entity nas duas interfaces. Na interface flat, `predict(observations)` aplica os eventos de observação do passo a essas observações entity, tal como faz a interface entity, pelo que uma política de referência usada como controlador toma as mesmas ações nas duas interfaces. Isto não consome nenhum fluxo aleatório (o ruído é função de `random_seed`, do evento, do passo e do alvo), não regista nada no histórico nem nos KPIs de robustez e deixa as observações flat inalteradas. Quando a robustez está ativa, a referência business-as-usual nativa de `evaluate_v2()` recebe também a vista de observações com robustez do ambiente em cada passo (bem como as respetivas falhas de ação e de ativos), coincidindo com uma execução externa de `BusinessAsUsualAgent(env)` no mesmo cenário.

Uma ação de escada rolante (só na interface flat) é um alvo `building` cujo `target_feature` é o nome da ação, `escalator_<id>`; um evento `action` sobre ele altera o estado pedido a essa escada rolante.

Um sistema FV não tem ação. Um evento `asset` com alvo `pv` e `target_feature` `control` ou `both` coloca o sistema fora de serviço: não produz nada durante o evento, pelo que o consumo líquido, o custo, as emissões, a proveniência da energia e os KPIs FV usam produção nula nesses passos. A referência business-as-usual vê a mesma falha. Só com `telemetry`, o sistema FV continua a produzir e apenas as suas observações ficam ocultas.

## Diagnóstico entity

Ative o bundle de diagnóstico quando usar observações entity:

```json
"observation_bundles": {
  "entity_robustness": {"active": true}
}
```

Isto acrescenta variáveis de distrito para o estado ativo, as contagens de corrupções do passo anterior e as falhas de ativos em curso. Também são expostos metadados leves em `observations["meta"]["robustness"]` e `observations["meta"]["runtime_status"]`. Em modo `known_faults`, os registos de `runtime_status["active_events"]` expostos ao agente incluem `start_time_step` e `active_duration_steps`, mas omitem `end_time_step` para não revelar antecipadamente o passo futuro de recuperação da falha; o registo interno dos eventos mantém `end_time_step` para execução, histórico e auditorias.

## KPIs

Quando a robustez está ativa, `evaluate_v2()` acrescenta contadores de distrito/edifício para o número de eventos, os passos de tempo ativos, as corrupções de observações/previsões/ações, as aplicações de indisponibilidade de ativos, as observações em falta e as ações descartadas (dropouts).

Em `MultiCommunityEnv`, a robustez mantém-se independente em cada comunidade filha. As linhas de portefólio agregam os KPIs de robustez `_count` da mesma forma que os outros KPIs de contagem.
