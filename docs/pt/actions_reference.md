# Referência de ações

As ações são normalizadas para o agente. O simulador converte-as em potência ou energia física usando a capacidade, a potência nominal, os limites dos ativos e `seconds_per_time_step`.

Versão em inglês: [../actions_reference.md](../actions_reference.md).

## Contrato geral

| Regra | Contrato |
|---|---|
| Limites | Lidos de `env.action_space` e `env.action_names`. Uma ação fora dos limites é cortada para eles; ver [Ações fora dos limites](#ações-fora-dos-limites). |
| Ações de armazenamento | Positivo carrega, negativo descarrega. |
| Ações de carregadores de VE | Positivo carrega o VE, negativo descarrega/V2G se estiver ativado. |
| Ações de aparelhos diferíveis | Comando binário de arranque. `action > trigger_threshold` tenta arrancar o próximo ciclo pendente (`trigger_threshold` predefinido: `0.5`). |
| Ações de escadas rolantes | Três estados: standby (`[0, 1/3[`), lento (`[1/3, 2/3[`) e normal (`[2/3, 1]`). |
| Energia interna | A energia aplicada por passo está em `kWh/step`. |
| Limites de potência | As potências nominais dos equipamentos e os limites de serviço estão em `kW`. |
| Restrições | As restrições do serviço de carregamento/elétrico podem cortar as ações antes da aplicação. |

## Ações flat

| Ação | Gama típica | Entidade | Efeito |
|---|---:|---|---|
| `cooling_or_heating_device` | `[-1, 1]` | building | Negativo controla o arrefecimento, positivo controla o aquecimento. Mutuamente exclusiva com ações separadas de arrefecimento/aquecimento. |
| `cooling_device` | `[0, 1]` | building | Controla a procura/setpoint de arrefecimento em edifícios dinâmicos. |
| `heating_device` | `[0, 1]` | building | Controla a procura/setpoint de aquecimento em edifícios dinâmicos. |
| `cooling_storage` | `[-limite_descarga, limite_carga]` | building | Carrega/descarrega o armazenamento térmico de arrefecimento (limitado em unidades térmicas pela potência térmica máxima do dispositivo e pelo pico da procura face à capacidade do depósito, com máximo `1.0`). |
| `heating_storage` | `[-limite_descarga, limite_carga]` | building | Carrega/descarrega o armazenamento térmico de aquecimento (limitado em unidades térmicas pela potência térmica máxima do dispositivo e pelo pico da procura face à capacidade do depósito, com máximo `1.0`). |
| `dhw_storage` | `[-limite_descarga, limite_carga]` | building | Carrega/descarrega o armazenamento de água quente sanitária (limitado em unidades térmicas pela potência térmica máxima do dispositivo e pelo pico da procura face à capacidade do depósito, com máximo `1.0`). |
| `electrical_storage` | `[-1, 1]` | building | Controla o BESS do edifício. |
| `electric_vehicle_storage_{charger_id}` | `[-1, 1]` ou `[0, 1]` | charger | Controla o VE ligado a um carregador. O limite negativo depende de `max_discharging_power`. |
| `deferrable_appliance_{appliance_id}` | `[0, 1]` | appliance | Comando binário de arranque (`0` desligado, `1` ligado) para o próximo ciclo viável. |
| `escalator_{escalator_id}` | `[0, 1]` | escalator | Seleciona o funcionamento em standby, lento ou normal. |
| `market_bid_quantity` (`market_bid_quantity_{level}` com `bid_levels > 1`) | `[-1, 1]` | building | Quantidade de compra (`> 0`) ou venda (`< 0`) no lance P2P para o intervalo `t + 1`, escalada por `max_bid_quantity_kwh` (ou pelo limite físico de troca num passo do edifício). Ativada automaticamente quando `community_market` usa um mecanismo com lances. |
| `market_bid_price` (`market_bid_price_{level}` com `bid_levels > 1`) | `[0, 1]` | building | Preço limite normalizado do lance P2P para o intervalo `t + 1`, mapeado linearmente em `[grid_export_price, grid_import_price]` em `t + 1`. Ativada automaticamente quando `community_market` usa um mecanismo com lances. |

## Ações fora dos limites

As duas interfaces aplicam uma só regra a uma ação fora de `env.action_space`:
é cortada para o limite mais próximo antes de chegar ao equipamento. Vale para
os vetores de ações flat, para os vetores flat enviados a um ambiente entity e
para os payloads entity `tables` e `map`. Uma ação dentro dos limites é aplicada
tal como foi enviada, bit a bit. As ações `NaN` e infinitas não são cortadas:
`step()` rejeita-as com um `ValueError`. O CityLearn 3.6.0 aplicava as ações flat
tal como eram enviadas e cortava só as tabelas e os mapas entity.

Por exemplo, com `cooling_storage` limitado a `[-0.25, 0.25]`, uma ação de
`0.75` carrega o depósito como `0.25`. Depois aplicam-se os limites do
equipamento (potência, capacidade, SOC) como habitualmente.

## Conversão física

Ação do BESS:

```text
energy_kwh_step = action * nominal_power_kw * seconds_per_time_step / 3600
```

Ação do carregador de VE:

```text
charge_energy_kwh_step = positive_action * max_charging_power_kw * seconds_per_time_step / 3600
discharge_energy_kwh_step = negative_action * max_discharging_power_kw * seconds_per_time_step / 3600
```

Depois da conversão, o ativo aplica o SOC, a capacidade, a eficiência, as curvas de potência e as restrições de serviço.

## Lógica de arranque dos aparelhos diferíveis

Um ciclo só arranca quando todas as condições se verificam:

| Condição | Regra |
|---|---|
| Ciclo pendente | Existe um ciclo com o estado `pending`. |
| Limiar da ação | `action > trigger_threshold` (predefinido `0.5`). |
| Janela de arranque | `earliest_start_time_step <= current_global_time_step <= latest_start_time_step`. |
| Prazo | `current + duration_steps - 1 <= deadline_time_step`. |
| Janela do episódio | O ciclo completo cabe dentro do episódio atual. |
| Margem e corte de energia | Nenhum corte de energia ativo bloqueia o arranque (ou o fornecimento local em ilha cobre-o) e a margem do serviço elétrico do edifício comporta a potência inicial do ciclo (verificada de forma causal em `can_start`). |

Se o agente tentar tarde demais, o arranque é rejeitado. Se `latest_start_time_step` passar sem um arranque válido, o ciclo é marcado como falhado. Os atributos `must_run` e `priority` do calendário são apenas observacionais: o simulador nunca arranca automaticamente um ciclo `must_run` nem impõe ordenação por prioridade.

Recomendação para controladores: use `deferrable_appliance_can_start` como sinal de prontidão e envie `1.0` apenas quando pretender um arranque.

## Controlo das escadas rolantes

A ação de uma escada rolante só é contínua por compatibilidade com os agentes;
é discretizada em três estados de funcionamento. `standby` consome a potência
de standby e deixa por servir qualquer procura de passageiros acima de
`service_threshold_passengers`. Tanto `slow` como `normal` servem a procura
agregada. `available=0` força o standby. Este modelo não simula filas de
passageiros nem limites de capacidade.

## Ações entity

| Tabela | Feature | Corresponde a |
|---|---|---|
| `building` | nomes das ações do edifício | `cooling_storage`, `dhw_storage`, `electrical_storage`, `market_bid_quantity`, `market_bid_price`, etc. |
| `charger` | `electric_vehicle_storage` | Uma linha por carregador ativo. |
| `deferrable_appliance` | `start` | Uma linha por aparelho ativo. |

Payload por tabelas:

```python
actions = {
    "tables": {
        "building": [[0.0, 0.2, -0.1]],
        "charger": [[1.0], [0.0]],
        "deferrable_appliance": [[1.0]]
    }
}
```

Payload por mapa (as chaves são `<tipo>:<id>`, com os IDs listados em `env.entity_specs["actions"][<tipo>]["ids"]`;
os IDs de carregadores e equipamentos diferíveis são `<edifício>/<equipamento>`, aqui de `citylearn_challenge_2022_phase_all_plus_evs`):

```python
actions = {
    "map": {
        "building:Building_1": {"electrical_storage": 0.1},
        "charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.7},
        "deferrable_appliance:Building_1/deferrable_appliance_1": {"start": 1.0}
    }
}
```

## Ordem no passo

A ordem simplificada das ações do edifício (CityLearn 3.9.x) é:

1. Resolver as ações ativas/inativas e aplicar eventuais falhas de canal de ação/ativo da robustez.
2. Atualizar as procuras dinâmicas (quando aplicável), os equipamentos AVAC e o armazenamento térmico.
3. Atualizar a carga não deslocável.
4. Repartir a margem do serviço elétrico entre as potências viáveis dos ativos elétricos controláveis (BESS, carregadores de VE, aparelhos diferíveis e escadas rolantes).
5. Atualizar o BESS (quando `electrical_storage_action < 0`, a descarga do BESS tem prioridade sobre os outros consumos elétricos controláveis).
6. Atualizar os carregadores de VE.
7. Atualizar os aparelhos diferíveis.
8. Atualizar as escadas rolantes.
9. Atualizar o balanço líquido, as recompensas, os KPIs e as observações.

(No CityLearn 3.6.0, as restrições elétricas eram aplicadas antes das atualizações térmicas e da carga não deslocável.)

Durante um corte de energia, os limites da ligação à rede não se aplicam e o fornecimento local em ilha governa o despacho: as descargas do armazenamento térmico correm primeiro, seguidas da descarga do BESS e (quando `power_outage.vehicle_to_building` é `true`) da descarga V2B dos VE limitada à carga do edifício que resta após a produção FV e a saída da bateria (para que nada seja exportado para a rede em falha). De seguida, são servidas as cargas de AVAC e a carga não deslocável, seguidas dos aparelhos diferíveis (`deferrable`) e das cargas das escadas rolantes (`escalator`) antes do carregamento de armazenamento: o carregamento do armazenamento térmico (ação positiva de `cooling_storage`, `heating_storage` ou `dhw_storage`), o carregamento do BESS e o carregamento dos VE correm por último, usando apenas o excedente solar local que resta depois dessas cargas. (Até ao CityLearn 3.8.0, o carregamento do armazenamento térmico corria logo a seguir ao seu equipamento, antes dos outros equipamentos e da carga não deslocável.)
