# Referência de observações

Esta página é o dicionário de observações do simulador. Serve de contrato legível por pessoas e por máquinas para wrappers, Offline RL, GraphRL e políticas Transformer.

Versão em inglês: [../observations_reference.md](../observations_reference.md).

## Contrato de unidades

| Padrão do nome | Unidade | Exemplo |
|---|---:|---|
| `_power_kw`, `_kw`, `headroom_kw` | `kw` | `generation_power_kw`, `charging_slack_kw`. |
| `_kwh_step` | `kwh_step` | `net_energy_prev_3_mean_kwh_step`. |
| `_kwh` | `kwh` | `capacity_kwh`, `energy_to_full_kwh`. |
| `soc`, `_soc`, `_ratio` | `ratio` | `soc`, `electrical_storage_soc`, `urgency_ratio`. |
| `_time_step`, `_steps` | `time_step` | `connected_ev_departure_time_step`, `slack_steps` (contagem regressiva relativa de passos). |
| `hours_until_*`, `*_hours` | `h` | `hours_until_departure`, `start_window_width_hours`. |
| `*_count`, `*_count_previous` | `count` | `active_buildings_count`, `robustness_observation_corruption_count_previous`. |
| `electricity_pricing`, `forecast_price_*` | `currency_per_kwh` | Moeda definida pelo dataset. |
| `dr_*_eur_per_kwh` | `eur_per_kwh` | Preços de liquidação da resposta à procura. |
| `carbon_intensity` | `kgco2_per_kwh` | Fator de emissões da rede. |
| Temperaturas | `deg_c` | `outdoor_dry_bulb_temperature`. |
| Humidade relativa | `percent` | `outdoor_relative_humidity`. |
| Irradiância | `w_per_m2` | `direct_solar_irradiance`. |

As unidades em `entity_specs` provêm de um mapa canónico explícito de unidades por feature (mais padrões parametrizados restritos para fases, escadas rolantes e previsões), produzindo zero unidades `"unknown"` em todos os schemas incluídos.

Valores sentinela comuns (também expostos em `entity_specs["sentinels"]`):

| Valor | Significado |
|---:|---|
| `-1.0` | Quantidade indisponível ou desligada (`UNAVAILABLE_SENTINEL`): SOC de VE desligado, campos de VE em falta no carregador, prazos/contagens indisponíveis ou índices de aresta ausentes (`-1`). |
| `1e6` | Margem elétrica ilimitada (`UNLIMITED_HEADROOM_KW`). |
| `-9999.0` | Feature mascarada pela lista branca `hidden_faults` de `robustness.agent_observation_contract` (`MASKED_CONTRACT_VALUE`). |
| `0.0` | Quantidade fisicamente nula, flag binária falsa ou `dr_baseline_power_kw` inativo/inválido (em par com `dr_baseline_valid = 0.0`). |

## Observações flat

As observações flat são controladas por `schema["observations"]`. Com `central_agent=True`, as observações marcadas com `shared_in_central_agent=true` aparecem apenas uma vez no vetor central.

### Calendário

| Observação | Unidade | Significado |
|---|---:|---|
| `month` | 1-12 | Mês. |
| `day_type` | 1-8 | Dia da semana (`1=segunda` a `7=domingo`) ou feriado (`8`). Nas codificações cíclicas (normalização periódica `flat` e `entity_temporal_derived`), `day_type == 8` mapeia para o ângulo de domingo (`7`) com `is_weekend = 1.0`, mantendo a mesma fase cíclica entre `flat` e `entity`. |
| `hour` | 1-24 | Hora. |
| `minutes` | 0-59 | Minuto, apenas se existir no dataset. |
| `seconds` | 0-59 | Segundo, necessário para datasets com resolução inferior ao minuto. |
| `daylight_savings_status` | binário | Estado da hora de verão. |

### Meteorologia

| Observação | Unidade | Significado |
|---|---:|---|
| `outdoor_dry_bulb_temperature` | C | Temperatura exterior. |
| `outdoor_relative_humidity` | percentagem | Humidade relativa exterior. |
| `diffuse_solar_irradiance` | W/m2 | Irradiância difusa. |
| `direct_solar_irradiance` | W/m2 | Irradiância direta. |
| `*_predicted_1/2/3` | mesma unidade | Horizontes de previsão tal como codificados pelo dataset. |

O simulador não assume horizontes de previsão fixos. São os que o dataset fornecer.

### Preço e carbono

| Observação | Unidade | Significado |
|---|---:|---|
| `electricity_pricing` | moeda/kWh | Preço atual de importação da rede. |
| `electricity_pricing_predicted_1/2/3` | moeda/kWh | Previsões de preço. |
| `carbon_intensity` | kgCO2/kWh | Intensidade carbónica da rede. |

### Cargas, conforto e AVAC

| Observação | Unidade | Significado |
|---|---:|---|
| `indoor_dry_bulb_temperature` | C | Temperatura interior. |
| `average_unmet_cooling_setpoint_difference` | C | Violação média do setpoint de arrefecimento. |
| `indoor_relative_humidity` | percentagem | Humidade relativa interior. |
| `occupant_count` | pessoas | Ocupação. |
| `indoor_dry_bulb_temperature_cooling_set_point` | C | Setpoint de arrefecimento. |
| `indoor_dry_bulb_temperature_heating_set_point` | C | Setpoint de aquecimento. |
| `indoor_dry_bulb_temperature_cooling_delta` | C | Delta de arrefecimento controlado. |
| `indoor_dry_bulb_temperature_heating_delta` | C | Delta de aquecimento controlado. |
| `comfort_band` | C | Banda de conforto. |
| `hvac_mode` | enum | 0 desligado, 1 arrefecimento, 2 aquecimento, 3 automático. |
| `cooling_demand` | kWh/step | Procura térmica de arrefecimento. |
| `heating_demand` | kWh/step | Procura térmica de aquecimento. |
| `dhw_demand` | kWh/step | Procura de água quente sanitária. |
| `non_shiftable_load` | kWh/step | Carga elétrica não flexível. |
| `cooling_device_efficiency` | COP/rácio | Eficiência do equipamento de arrefecimento. |
| `heating_device_efficiency` | COP/rácio | Eficiência do equipamento de aquecimento. |
| `dhw_device_efficiency` | COP/rácio | Eficiência do equipamento de AQS. |

### Armazenamento, FV e energia líquida

| Observação | Unidade | Significado |
|---|---:|---|
| `cooling_storage_soc` | rácio | SOC do armazenamento de arrefecimento. |
| `heating_storage_soc` | rácio | SOC do armazenamento de aquecimento. |
| `dhw_storage_soc` | rácio | SOC do armazenamento de AQS. |
| `electrical_storage_soc` | rácio | SOC do BESS. |
| `*_electricity_consumption` | kWh/step | Consumo de eletricidade por uso final. |
| `electrical_storage_electricity_consumption` | kWh/step | Consumo do BESS, positivo no carregamento e negativo na descarga. |
| `solar_generation` | kWh/step | Produção FV depois da conversão do modo FV no último intervalo liquidado (`t - 1`, `0.0` em `t = 0`), como valor positivo. `Building.solar_generation` guarda a mesma série com valores negativos. |
| `net_electricity_consumption` | kWh/step | Importação positiva, exportação negativa, no último intervalo liquidado (`t - 1`, `0.0` em `t = 0`). |
| `power_outage` | binário | Estado de corte de energia. |
| `power_outage_unserved_energy` | kWh/step | Carga não servida durante um corte de energia, como no KPI `power_outage_normalized_unserved_energy_total`. Zero sem corte. Apenas na interface flat; a tabela entity `building` não a inclui. |
| `available_grid_power` | kW | Limite de importação da rede para o intervalo seguinte: o menor entre o `import_kw` estático e a série de [potência de rede disponível](schema_reference.md#potência-de-rede-disponível). Apenas com uma série. Apenas na interface flat; na interface entity, as features de margem (headroom) do edifício seguem o limite. |
| `market_cleared_price` | moeda/kWh | Preço contratual P2P fechado para o intervalo que começa em `t` (`0.0` em `t = 0` ou quando `t` não teve troca). Ativada automaticamente quando `community_market` usa lances. |
| `market_cleared_quantity_kwh` | kWh/step | Obrigação líquida de compra (`> 0`) ou venda (`< 0`) P2P do edifício fechada para o intervalo `t` (`0.0` em `t = 0`). Ativada automaticamente quando `community_market` usa lances. |
| `market_next_grid_import_price` | moeda/kWh | Teto tarifário publicado de importação da rede pública para o intervalo de licitação `t + 1` (usado para descodificar `market_bid_price` em `[0, 1]`). Ativada automaticamente quando `community_market` usa lances. |
| `market_next_grid_export_price` | moeda/kWh | Piso tarifário publicado de exportação para a rede pública no intervalo de licitação `t + 1` (usado para descodificar `market_bid_price` em `[0, 1]`). Ativada automaticamente quando `community_market` usa lances. |
| `market_last_clearing_price` | moeda/kWh | Preço público de clearing do último intervalo liquidado `t - 1` (`0.0` em `t = 0` ou sem troca em `t - 1`); partilhada uma vez em `central_agent=True`. |
| `market_last_clearing_volume_kwh` | kWh/step | Volume total P2P transacionado no último intervalo liquidado `t - 1` (`0.0` em `t = 0`); partilhada uma vez em `central_agent=True`. |

### Observações flat de VE e carregadores

As chaves auxiliares do schema são expandidas por carregador.

| Chave do schema | Chave expandida | Unidade | Significado |
|---|---|---:|---|
| `electric_vehicle_charger_connected_state` | `electric_vehicle_charger_{id}_connected_state` | binário | VE ligado e pronto. |
| `connected_electric_vehicle_at_charger_departure_time` | `connected_electric_vehicle_at_charger_{id}_departure_time` | passos | Passos até à partida. |
| `connected_electric_vehicle_at_charger_required_soc_departure` | `connected_electric_vehicle_at_charger_{id}_required_soc_departure` | rácio | SOC exigido à partida. |
| `connected_electric_vehicle_at_charger_soc` | `connected_electric_vehicle_at_charger_{id}_soc` | rácio | SOC do VE ligado. |
| `connected_electric_vehicle_at_charger_battery_capacity` | `connected_electric_vehicle_at_charger_{id}_battery_capacity` | kWh | Capacidade da bateria do VE ligado. |
| `electric_vehicle_charger_incoming_state` | `electric_vehicle_charger_{id}_incoming_state` | binário | Existe um VE a chegar. |
| `incoming_electric_vehicle_at_charger_estimated_arrival_time` | `incoming_electric_vehicle_at_charger_{id}_estimated_arrival_time` | passos | Passos até à chegada estimada. |
| `incoming_electric_vehicle_at_charger_estimated_soc_arrival` | `incoming_electric_vehicle_at_charger_{id}_estimated_soc_arrival` | rácio | SOC estimado à chegada. |

### Observações flat de aparelhos diferíveis

As chaves auxiliares `deferrable_appliance_*` são expandidas por aparelho. Os mesmos campos aparecem na tabela entity `deferrable_appliance`.

| Feature | Unidade | Significado |
|---|---:|---|
| `pending`, `running`, `can_start`, `deadline_missed` | binário | Indicadores do estado do ciclo. |
| `earliest_start_time_step`, `latest_start_time_step`, `deadline_time_step` | passo global | Janela de flexibilidade e prazo. |
| `hours_until_latest_start`, `hours_until_deadline` | horas | Tempo restante. |
| `slack_steps` | passos | Folga restante até ao último arranque. |
| `slack_ratio`, `urgency_ratio` | rácio | Folga e urgência normalizadas. |
| `cycle_duration_steps` | passos | Duração do ciclo. |
| `cycle_energy_kwh` | kWh | Energia total do ciclo. |
| `remaining_energy_kwh` | kWh | Energia ainda por servir. |
| `current_step_energy_kwh` | kWh/step | Energia do ciclo no passo atual. |
| `priority` | rácio | Prioridade externa (apenas observacional; não imposto pelo simulador). |
| `must_run` | binário | Pedido de serviço obrigatório (apenas observacional; não imposto pelo simulador). |
| `cycle_average_power_kw`, `cycle_peak_power_kw` | kW | Potência média e de pico do ciclo. |
| `cycle_load_factor_ratio`, `cycle_peak_step_offset_ratio` | rácio | Descritores do perfil do ciclo. |
| `remaining_duration_steps` | passos | Duração restante do ciclo. |
| `remaining_average_power_kw`, `current_step_power_kw` | kW | Potência média restante e potência do passo atual. |

Os limites das features `*_kwh` vêm das definições dos ciclos dos aparelhos do
edifício: `cycle_energy_kwh` e `remaining_energy_kwh` ficam em [0, maior energia
de ciclo] e `current_step_energy_kwh` em [0, maior energia por passo]. Ver
[limites das observações](interfaces_flat_entity.md#limites-das-observações).

### Observações flat de escadas rolantes

As chaves auxiliares `escalator_*` são expandidas por escada rolante na interface flat.

| Feature | Unidade | Significado |
|---|---:|---|
| `passengers_from_trains_15min`, `background_pedestrians_15min`, `passengers_expected_15min` | passageiros/passo | Fontes de procura agregada e procura total. |
| `people_detected`, `available`, `service_required`, `service_met` | binário | Indicadores simples de procura, disponibilidade e serviço. |
| `passing_trains` | contagem | Comboios de passagem; duplicados de chegada/partida na fonte não são contados duas vezes. |
| `minutes_to_next_train` | minutos | Tempo até ao próximo comboio relevante. |
| `state`, `requested_state` | enum `0–2` | Estado de standby, lento ou normal. |
| `power_kw` | kW | Potência de funcionamento aplicada. |
| `unserved_passengers_15min` | passageiros/passo | Procura deixada por servir em standby. |

## Tabelas entity

O modo entity devolve `tables`, `edges` e `meta`. As features disponíveis dependem do schema, dos ativos em serviço e dos bundles ativados.

### `district`

| Grupo de features | Bundle | Unidade | Significado |
|---|---|---:|---|
| Observações flat partilhadas | legacy | varia | Observações partilhadas do primeiro edifício. |
| Previsões `*_predicted_*` | `entity_forecasts_existing` | varia | Previsões do dataset. |
| `community_*_power_kw` | `entity_community_operational` | kW | Agregados de potência do distrito/comunidade (`net`, `import`, `export`, `pv`, `bess`, `ev`); `community_import_power_kw` e `community_export_power_kw` reportam a importação (`max(community_net, 0)`) e exportação (`max(-community_net, 0)`) líquidas do alimentador. |
| `community_*_headroom_kw` | `entity_community_operational` | kW | Agregados da margem de importação/exportação (`1e6` quando qualquer membro ou fase ativa é ilimitada, alinhado com a margem do edifício). |
| `community_flexible_*_power_capacity_kw`, `community_flexible_energy_*_kwh` | `entity_community_operational` | misto | Capacidade agregada de potência flexível de carregamento/descarga e folga de energia armazenada. |
| `active_buildings_count`, `active_chargers_count`, `active_evs_count` | `entity_community_operational` | contagem | Contagens da topologia ativa. |
| `topology_version` | `entity_community_operational` | índice | Versão atual da topologia. |
| `dr_active` | `entity_demand_response` | binário | Se está ativo um pedido de resposta à procura neste passo. |
| `dr_issuer_code` | `entity_demand_response` | enum | Código do emissor do pedido: `1=dso`, `2=tso`, `0=none/unknown`. |
| `dr_direction` | `entity_demand_response` | enum | Direção na perspetiva da carga: `1=up`, `-1=down`, `0=none`. |
| `dr_target_power_kw` | `entity_demand_response` | kW | Potência alvo ativa do distrito. |
| `dr_baseline_power_kw` | `entity_demand_response` | kW | Potência líquida de referência (com sinal) congelada para o pedido ativo quando `dr_baseline_valid == 1.0` (`0.0` quando inativo ou inválido). |
| `dr_baseline_valid` | `entity_demand_response` | binário | Indicador explícito de validade de `dr_baseline_power_kw` (`1.0` quando ativo com referência válida, `0.0` quando inativo ou inválido), evitando colisões de sentinela com referências negativas de exportação líquida. |
| `dr_time_remaining_hours` | `entity_demand_response` | horas | Tempo restante na janela de ativação inclusiva. |
| `dr_activation_price_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Preço creditado pela energia entregue. |
| `dr_shortfall_penalty_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Preço de penalização pela energia em falta (shortfall). |
| `dr_previous_delivered_power_kw` | `entity_demand_response` | kW | Potência entregue liquidada no passo DR ativo anterior (mantida em `t_end + 1`, depois `0.0`). |
| `dr_previous_shortfall_power_kw` | `entity_demand_response` | kW | Potência em falta liquidada no passo DR ativo anterior (mantida em `t_end + 1`, depois `0.0`). |
| `community_net_prev_3_mean_kwh_step` | `entity_temporal_derived` | kWh/step | Média móvel de 3 passos da energia líquida comunitária. |
| `hour_sin/cos`, `day_type_sin/cos`, `month_sin/cos`, `is_weekend` | `entity_temporal_derived` | adimensional/flag | Features cíclicas de calendário (emitidas apenas em `district`; `hour_sin/cos` usam a hora fracionária incluindo minutos e segundos; `day_type == 8` mapeia para domingo com `is_weekend = 1.0`). O `time_step` em bruto fica apenas no `meta` do payload. |
| `forecast_price_next_*`, `forecast_community_{load,pv,net}_next_*` | `entity_forecasts_derived` | misto | Previsões pontuais em horizontes `>= seconds_per_time_step` (por exemplo 15m/1h/3h/6h/24h em dados de 15 minutos, 1h/3h/6h/24h em dados horários); a sua origem é declarada em `meta.forecast_config`. |
| `market_cleared_price`, `market_cleared_volume_kwh`, `market_last_clearing_price`, `market_last_clearing_volume_kwh` | `entity_market` | moeda/kWh, kWh | Preço e volume P2P do distrito fechados para o intervalo `t`, mais o resumo liquidado de `t - 1` (`observations["meta"]["community_market"]` expõe também `enabled`, `type`, `uses_bids`, `cleared_price`, `cleared_volume_kwh`). |

O `request_id` da resposta à procura e os metadados estruturados do pedido são expostos em `observations["meta"]["demand_response"]` apenas quando `demand_response` está ativa, enquanto a validade numérica da referência é emitida diretamente como `dr_baseline_valid` em `district`. Do mesmo modo, `observations["meta"]["robustness"]` e `observations["meta"]["runtime_status"]` só são incluídos quando a robustez ou `entity_robustness` está ativa (e são omitidos em `hidden_faults`). As definições explícitas `active: false` em `schema["observations"]` são respeitadas em todas as tabelas flat, legacy, base, diferíveis e bundles (exceto nos canais `market_*`, que são ativados automaticamente quando `community_market` usa um mecanismo ativo com lances, salvo se desativados em `inactive_observations` ou `"observation_bundles": {"entity_market": false}`).

### `building`

| Grupo de features | Bundle | Unidade | Significado |
|---|---|---:|---|
| Observações flat do edifício ativo | legacy | varia | Features flat não partilhadas e não específicas de ativos (com `entity_core_electrical` ativo, as colunas legacy `charging_building_headroom_kw` e `charging_building_export_headroom_kw` são omitidas a favor das canónicas `building_import_headroom_kw` e `building_export_headroom_kw`). |
| `net/import/export/load/pv/bess/ev_charging_power_kw` | `entity_core_electrical` | kW | Potência elétrica canónica liquidada em `t - 1` por componente (`load_power_kw` é a carga elétrica total liquidada do edifício: `cooling + heating + dhw + non_shiftable + deferrable + escalators + carregamento positivo por carregador de VE`, excluindo BESS e descarga V2G). |
| `charging_total_service_power_kw` | `entity_core_electrical` | kW | Potência total do serviço de carregamento. |
| `charging_phase_{L}_power_kw` | `entity_core_electrical` | kW | Potência de carregamento atual por fase. |
| `pv_surplus_power_kw` | `entity_core_electrical` | kW | Excedente de potência FV local depois da carga total do edifício: `max(pv_power_kw - load_power_kw, 0)`. |
| `building_import/export_headroom_kw`, `import/export_phase_headroom_kw` | `entity_core_electrical` | kW | Margem elétrica local atual (`1e6` quando ilimitada ou quando alguma fase ativa é ilimitada; reflete `available_grid_power` do passo `t` quando configurada). |
| `flexible_*_power_capacity_kw`, `flexible_energy_*_kwh` | `entity_core_electrical` | misto | Capacidade agregada de potência flexível de carregamento/descarga e folga de energia do BESS e dos VE ligados. |
| `net_energy_prev_3_mean_kwh_step` | `entity_temporal_derived` | kWh/step | Média móvel de 3 passos da energia líquida do edifício. |
| `forecast_{load,pv,net}_next_*` | `entity_forecasts_derived` | kW | Previsões pontuais do edifício em horizontes `>= seconds_per_time_step`. |
| `market_cleared_price`, `market_cleared_quantity_kwh`, `market_next_grid_import_price`, `market_next_grid_export_price` | `entity_market` | moeda/kWh, kWh | Preço contratual P2P e quantidade com sinal fechados para o edifício no intervalo `t`, mais o teto de importação e piso de exportação da rede publicados para o leilão de `t + 1`. |

### `charger`

| Feature | Bundle | Unidade | Significado |
|---|---|---:|---|
| `connected_state`, `incoming_state` | legacy | flag | Estado atual de ligação/chegada do VE. |
| `connected_ev_soc`, `connected_ev_required_soc_departure` | legacy | rácio | Campos de SOC do VE ligado (`-1.0` quando desligado). |
| `connected_ev_battery_capacity_kwh` | legacy | kWh | Capacidade do VE ligado (`-1.0` quando desligado). |
| `connected_ev_departure_time_step` | legacy | passos | Contagem regressiva relativa de passos até à partida (`-1.0` quando desligado ou desconhecido). |
| `incoming_ev_estimated_soc_arrival` | legacy | rácio | SOC à chegada do VE que vai chegar (`-1.0` quando não há VE a chegar). |
| `incoming_ev_estimated_arrival_time_step` | legacy | passos | Contagem regressiva relativa de passos até à chegada (`-1.0` quando não há VE a chegar). |
| `max_charging_power_kw`, `max_discharging_power_kw` | legacy | kW | Limites de potência do carregador. |
| `min_charging_power_kw`, `min_discharging_power_kw` | `entity_base` | kW | Potências mínimas técnicas. |
| `charger_efficiency_ratio` | `entity_base` | rácio | Eficiência fixa/predefinida. |
| `phase_connection_L1/L2/L3` | `entity_base` | flag | Ligação de fase; `all_phases` marca todas as fases. |
| `commanded_power_kw`, `applied_power_kw` | `entity_core_electrical` | kW | Potência comandada e aplicada canónica do carregador (liquidada em `t - 1`). |
| `hours_until_departure`, `time_until_departure_ratio` | `entity_core_electrical` | horas/rácio | Tempo utilizável restante de carregamento do VE ligado até à partida, incluindo o passo atual tanto em agendas de base 0 como de base 1 (`-1.0` quando indisponível). |
| `energy_to_required_soc_kwh`, `required_average_power_kw` | `entity_core_electrical` | kWh/kW | Energia armazenada ainda necessária para atingir o SOC de partida, e a potência média AC do carregador que a armazena até à partida (eficiência do carregador vezes eficiência num sentido da bateria do VE, à potência máxima do carregador). |
| `charging_slack_kw`, `charging_priority_ratio` | `entity_core_electrical` | kW/rácio | Descritores da urgência de carregamento, a partir de `required_average_power_kw` (AC) e da potência do carregador. |
| `connected_ev_soc_min_ratio` | `entity_core_electrical` | rácio | SOC mínimo permitido do VE ligado (`-1.0` quando desligado); a folga de energia armazenada do VE (`energy_available_kwh`, `energy_to_full_kwh`) fica na tabela `ev`. |
| `can_charge`, `can_discharge`, `available_charge/discharge_power_kw`, `available_charge/discharge_action_normalized` | `entity_core_electrical` | misto | Capacidade de ação viável atual do carregador depois das curvas de potência da bateria do VE, limites de SOC, disponibilidade, corte de energia e margem. As potências são do lado AC, no carregador. |
| `max_deliverable_energy_until_departure_kwh`, `departure_energy_margin_kwh` | `entity_core_electrical` | kWh | Energia armazenada ainda entregável até à partida com os limites atuais (potência AC vezes as eficiências do carregador e da bateria do VE) e a sua margem sobre a energia exigida. |
| `departure_feasibility_ratio`, `min_required_action_normalized` | `entity_core_electrical` | rácio | Pressão do prazo; valores acima de `1` indicam que o alvo precisa de mais do que a ação viável/máxima atual. `min_required_action_normalized` é `required_average_power_kw / max_charging_power_kw`. |
| `charge_efficiency_at_max_ratio`, `discharge_efficiency_at_max_ratio` | `entity_core_electrical` | rácio | Valores da curva de eficiência à potência máxima. |
| `incoming_ev_required_soc_departure`, `incoming_ev_departure_time_step` | `entity_core_electrical` | rácio/passos | Requisito de partida e contagem regressiva relativa do VE que vai chegar, quando conhecidos (`-1.0` quando ausentes). |
| `incoming_ev_hours_until_departure`, `incoming_ev_time_until_departure_ratio` | `entity_core_electrical` | horas/rácio | Pressão temporal do VE que vai chegar (`-1.0` quando ausente). |
| `last_requested_*`, `last_limited_*`, `last_projection_error_kw` | `entity_action_feedback` | misto | Pedido bruto anterior da política, comando depois das restrições e erro de projeção (`applied_power_kw` em `entity_core_electrical` é a coluna canónica de potência aplicada). |
| `applied_energy_prev_15m_kwh`, `applied_power_mean_prev_15m_kw`, `time_since_last_nonzero_action_hours` | `entity_action_feedback` | misto | Histórico curto de ações e da sua aplicação (`applied_energy_prev_15m_kwh` e `applied_power_mean_prev_15m_kw` só são emitidas quando `seconds_per_time_step <= 900`, sendo omitidas em schemas horários). |
| `clip_reason_*` | `entity_action_feedback` | flag | Causas de corte (clipping) aplicáveis a carregadores: disponibilidade, potência/banda morta, SOC, margem do edifício/fase/exportação ou corte de energia. |

### `ev`

A telemetria dinâmica dos VE (`soc`, `energy_available_kwh`, `energy_to_full_kwh`) é mascarada (`-1.0` no SOC, `0.0` nas energias) sempre que o veículo não está ligado (`charger_state != 1`) a um carregador ativo, preservando os metadados estáticos de placa.

| Feature | Bundle | Unidade | Significado |
|---|---|---:|---|
| `soc` | legacy | rácio | SOC do VE ligado (`-1.0` quando desligado). |
| `battery_capacity_kwh` | legacy | kWh | Capacidade da bateria do VE. |
| `depth_of_discharge_ratio` | legacy | rácio | Profundidade de descarga permitida. |
| `soc_min_ratio`, `soc_max_ratio` | `entity_core_electrical` | rácio | Limites estáticos canónicos de SOC do VE. |
| `energy_available_kwh`, `energy_to_full_kwh` | `entity_core_electrical` | kWh | Energia utilizável do VE ligado e [energia até à carga completa](#energia-até-à-carga-completa) (`0.0` quando desligado). |

### `storage`

| Feature | Bundle | Unidade | Significado |
|---|---|---:|---|
| `soc`, `capacity_kwh`, `nominal_power_kw`, `electricity_consumption_kwh` | legacy | misto | SOC canónico do BESS, capacidade/potência nominal estática e consumo liquidado. |
| `efficiency_ratio` | `entity_base` | rácio | Eficiência nominal estática de ida e volta (round-trip). |
| `phase_connection_L1/L2/L3` | `entity_base` | flag | Ligação de fase do armazenamento. |
| `max_charge_power_kw`, `max_discharge_power_kw` | `entity_core_electrical` | kW | Potências máximas atuais (`nominal_power` vezes curvas de potência dependentes do SOC). |
| `energy_to_full_kwh`, `energy_available_kwh` | `entity_core_electrical` | kWh | Margem de energia ([energia até à carga completa](#energia-até-à-carga-completa)) e energia disponível. |
| `can_charge`, `can_discharge`, `available_charge/discharge_power_kw`, `available_charge/discharge_action_normalized` | `entity_core_electrical` | misto | Capacidade de ação viável atual do BESS depois dos limites de SOC, corte de energia e margem, nos terminais da bateria. Durante uma falha de energia, o carregamento usa disponibilidade FV local causal a partir do excedente FV liquidado em `t - 1` (ou potência FV instalada em `t = 0`). |
| `charge_headroom_ratio`, `discharge_available_ratio`, `usable_soc_ratio` | `entity_core_electrical` | rácio | Margem de carregamento, energia de descarga e SOC dentro da gama utilizável do BESS, normalizados. |
| `soc_min_ratio` | `entity_core_electrical` | rácio | SOC mínimo permitido pela profundidade de descarga estática. |
| `last_requested_*`, `last_limited_*`, `last_applied_power_kw`, `last_projection_error_kw`, `clip_reason_*` | `entity_action_feedback` | misto | Pedido de ação anterior do BESS, comando limitado, potência aplicada e causas de corte aplicáveis (limite de potência, limite de SOC, margem do edifício/fase/exportação ou corte de energia). |
| `applied_energy_prev_15m_kwh`, `applied_power_mean_prev_15m_kw`, `time_since_last_nonzero_action_hours` | `entity_action_feedback` | misto | Histórico curto de ações e aplicação do BESS (`applied_energy_prev_15m_kwh` e `applied_power_mean_prev_15m_kw` só são emitidas quando `seconds_per_time_step <= 900`, sendo omitidas em schemas horários). |

### Energia até à carga completa

O SOC é relativo à capacidade nominal (`capacity_kwh`, `battery_capacity_kwh`).
As observações de SOC de armazenamento e de VE ligados (`electrical_storage_soc`,
`cooling/heating/dhw_storage_soc`, `storage.soc`, `ev.soc` e
`charger.connected_ev_soc`) reportam de forma consistente o SOC pós-standby
(`energy_init / capacity`, após a perda em espera da transição anterior).
A perda de capacidade reduz a capacidade degradada interna onde `Battery.charge`
para, pelo que uma bateria degradada fica cheia abaixo de um SOC de 1. Na versão
2 da física, a predefinida, `storage.energy_to_full_kwh`,
`ev.energy_to_full_kwh` e `building.flexible_energy_to_full_kwh` refletem a
energia que a bateria ainda aceita. As features de carregamento derivadas delas
(`can_charge`, `available_charge_power_kw`,
`available_charge_action_normalized`, `charge_headroom_ratio`,
`max_deliverable_energy_until_departure_kwh`, `departure_energy_margin_kwh`,
`departure_feasibility_ratio` e as somas `flexible_charge_*` e
`community_flexible_*`) acompanham-nas. Escalares internos de degradação e curvas
variáveis por passo (`degraded_capacity_kwh`, `current_efficiency_ratio` e
`one_way_efficiency_ratio`) não são expostos como observações diretas ao agente.

### `pv`

Preenchida por omissão em `entity_base` sempre que um edifício tem um sistema FV (mesmo com `entity_core_electrical` desativado), continuando a respeitar `solar_generation: {"active": false}` (que remove as features dinâmicas de produção FV e mantém `installed_power_kw`). Os valores de produção correspondem ao intervalo liquidado `t - 1` (`0.0` em `t = 0`).

| Feature | Bundle | Unidade | Significado |
|---|---|---:|---|
| `generation_power_kw` | `entity_base` | kW | Produção FV como potência, no último intervalo liquidado (`t - 1`, `0.0` em `t = 0`). |
| `installed_power_kw` | `entity_base` | kW | Potência FV nominal instalada. |
| `generation_capacity_factor_ratio` | `entity_base` | rácio | `generation_power_kw / installed_power_kw`. |

### `deferrable_appliance`

As features base dos aparelhos diferíveis estão em `entity_base` e expõem as 21 colunas não redundantes de escalonamento, energia e potência: `pending`, `running`, `can_start`, `deadline_missed`, `hours_until_earliest_start`, `hours_until_latest_start`, `hours_until_deadline`, `start_window_width_hours`, `slack_steps`, `urgency_ratio`, `cycle_duration_steps`, `remaining_duration_steps`, `cycle_energy_kwh`, `remaining_energy_kwh`, `current_step_power_kw`, `start_power_kw`, `cycle_average_power_kw`, `cycle_peak_power_kw`, `priority` (apenas observacional; não imposto pelo simulador), `must_run` (apenas observacional; não imposto pelo simulador) e `must_start_now`. Os ciclos pendentes permanecem ocultos até `current_global >= announced_time_step` (por omissão `earliest_start_time_step` quando `announced_time_step` é omitido), e `can_start` usa apenas a janela de escalonamento, a falha de energia ativa (verificando o FV local causal mais o apoio prospetivo de BESS/V2B durante uma falha) e a margem liquidada em `t - 1` (ou os limites declarados em `t = 0`). Com `entity_action_feedback`, os aparelhos diferíveis expõem também `last_start_requested`, `last_start_applied`, `start_blocked` e `clip_reason_*`.

As previsões derivadas de carga e FV usam por omissão persistência diária causal
(`load_pv_method = "daily_persistence"`), recuando múltiplos inteiros do período
de persistência até o índice de origem estar estritamente no passado (`<= t - 1`,
pelo que o horizonte de `24h` lê `t - steps_per_day`), com arranque a frio causal
no Dia 0 (`t - 1` para `t > 0` e `0.0` em `t = 0`). Um schema pode definir
explicitamente `derived_forecasts.load_pv_method = "actual_future"` para
referências oráculo. `derived_forecasts.price_source` usa por omissão
`"known_future_market_input"` (preços futuros do dataset), salvo configuração em
contrário; quando configurado com `publication_aware_day_ahead_market_input`, o
preço respeita a fronteira de publicação declarada do mercado do dia seguinte: os
valores OMIE realizados só são expostos depois da publicação e, caso contrário, é
usado o fallback causal do schema (persistência diária na suite REC anual). As
origens exatas são expostas em `meta.forecast_config`; os adaptadores para o mundo
real devem preencher campos equivalentes a partir de previsões operacionais.

## Arestas entity

| Aresta | Forma | Liga |
|---|---:|---|
| `district_to_building` | `(n_buildings, 2)` | Linha 0 do distrito a cada edifício. |
| `building_to_charger` | `(n_chargers, 2)` | Edifício ao carregador. |
| `building_to_storage` | `(n_storage, 2)` | Edifício ao BESS. |
| `building_to_pv` | `(n_pv, 2)` | Edifício ao FV. |
| `building_to_deferrable_appliance` | `(n_appliances, 2)` | Edifício ao aparelho diferível. |
| `charger_to_ev_connected` | `(n_chargers, 2)` | Carregador ao VE ligado; linha `-1` quando ausente. |
| `charger_to_ev_connected_mask` | `(n_chargers,)` | Máscara das arestas de ligação válidas. |
| `charger_to_ev_incoming` | `(n_chargers, 2)` | Carregador ao VE que vai chegar (emitida apenas quando o dataset tem `charger_state == 2` e observações incoming ativas). |
| `charger_to_ev_incoming_mask` | `(n_chargers,)` | Máscara das arestas de chegada válidas (emitida apenas com `charger_to_ev_incoming`). |
