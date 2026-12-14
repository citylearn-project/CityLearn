# Modos de mercado comunitário e liquidação

Versão em inglês: [../community_market_modes.md](../community_market_modes.md).

O CityLearn separa a tarifa pública da rede elétrica de cada edifício (`pricing.csv`) da camada comunitária configurada em `schema["community_market"]`. Escolha o modo adequado ao problema de decisão do seu estudo:

| Modo | Configuração no schema | Quando usar | Ações e observações adicionadas |
|---|---|---|---|
| Apenas rede elétrica | Omitir `community_market` ou definir `{"enabled": false}` | Cada edifício liquida individualmente com a rede elétrica às suas tarifas de importação e exportação. | Nenhuma |
| Liquidação comunitária ex-post | `{"enabled": true, "type": "settlement", "attributes": {...}}` | Os excedentes e défices do mesmo passo são cruzados após a execução física através de um rácio tarifário, tarifas por membro ou pesos de importação, sem submissão de lances. | Nenhuma (`uses_bids = False`) |
| Leilão duplo uniforme P2P no passo anterior | `{"enabled": true, "type": "uniform_double_auction", "attributes": {...}}` | Os controladores submetem curvas de compra e venda preço-quantidade para o passo seguinte, descobrem endogenamente um preço de fecho e gerem armazenamento ou equipas multi-edifício face a contratos assumidos. | `market_bid_quantity`, `market_bid_price` (ou `_1..K`); 6 observações `market_*` e bundle `entity_market` |
| Mecanismo de mercado personalizado | `{"enabled": true, "type": "pacote.MeuMecanismo", "attributes": {...}}` | Pretende avaliar uma regra própria de fecho (como *pay-as-bid*, preço médio ou comissão de operador) dentro do ciclo de simulação e dos KPIs do CityLearn. | Definidas por `uses_bids` e `bid_levels` na subclasse de `MarketMechanism` |

Todos os modos são mutuamente exclusivos dentro de um mesmo ambiente comunitário. Em `MultiCommunityEnv`, comunidades distintas do mesmo portefólio podem usar configurações diferentes (`enabled: false`, `settlement`, `uniform_double_auction` ou um `MarketMechanism` personalizado).

## Operação apenas com a rede elétrica

Omita `community_market` ou defina `"enabled": false` quando os edifícios não transacionam localmente:

```json
{
  "community_market": {
    "enabled": false
  }
}
```

Cada edifício paga o preço de importação em `pricing.csv` pelo consumo líquido positivo (`e_{i,t} > 0`) e recebe zero pelas exportações, exceto quando está ativo um mecanismo com `grid_export_price`. Não são adicionadas ações de licitação nem observações de mercado, sem qualquer custo adicional de execução.

## Liquidação comunitária ex-post

A liquidação ex-post (`type: "settlement"`, implementada por `citylearn.market.SettlementMechanism`) é uma regra contabilística aplicada depois de realizadas as importações e exportações físicas no intervalo `t`, e não um mercado de lances. Os controladores escolhem apenas ações físicas dos equipamentos (`electrical_storage`, carregadores, AVAC e aparelhos diferíveis). Concluído o intervalo `t`, o CityLearn cruza as exportações físicas dos membros `max(-e_{i,t}, 0)` com as importações físicas `max(e_{i,t}, 0)` do mesmo passo:

1. O volume local é `min(total_export, total_import)` quando `local_trading_enabled` é `true` (ou `0` quando `local_trading_enabled` é `false`, permitindo tarifar operação pura com a rede usando tarifas por membro e remuneração de exportação).
2. Os exportadores partilham as vendas locais proporcionalmente à sua exportação física, enquanto os importadores recebem energia local proporcionalmente a `max(e_{i,t}, 0) * weight_i` (`import_member_weights`).
3. Cada kWh trocado localmente é faturado a `local_price_ratio_to_grid_import * grid_import_price` (ou às colunas locais de compra e venda em `tariff_files`), enquanto a importação residual paga a tarifa da rede e a exportação residual recebe `grid_export_price` com `"settlement_version": 2` (`0` com `"settlement_version": 1`).

```python
from citylearn.agents.baseline import RBCCommunityPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": "settlement",
    "attributes": {
        "local_price_ratio_to_grid_import": 0.8,
        "settlement_version": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(schema, episode_time_steps=25, render_mode="none", random_seed=0)
try:
    agent = RBCCommunityPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
    savings = float(
        kpis.loc[
            kpis["cost_function"] == "district_cost_community_market_savings_total_eur",
            "value",
        ].iloc[0]
    )
finally:
    env.close()
```

Consulte os [atributos de settlement](schema_reference.md#atributos-de-settlement-settlementmechanism) para todas as chaves de `attributes`, incluindo `tariff_files` por membro e `import_member_weights`. Chaves planas legadas do CityLearn 3.9 colocadas diretamente no topo de `community_market` fora de `attributes` lançam `ValueError` na construção do ambiente.

## Leilão duplo uniforme P2P no passo anterior

O leilão duplo uniforme (`type: "uniform_double_auction"`, implementado por `citylearn.market.UniformDoubleAuction`) introduz descoberta endógena de preços mantendo o contrato padrão do Gymnasium com uma única chamada `env.step(actions)`.

### Ciclo de vida num único passo

O vetor de ação de cada edifício junta os comandos físicos dos equipamentos para o intervalo `t` aos lances de mercado para o intervalo `t + 1`:

1. **Estado inicial (`env.reset()`):** Em `t = 0`, nenhum leilão prévio fechou para o intervalo inicial, pelo que os compromissos começam a zero (`q_{i,0} = 0`, `market_cleared_price = 0.0`, `market_cleared_quantity_kwh = 0.0`), enquanto `market_next_grid_import_price` e `market_next_grid_export_price` publicam desde logo os limites tarifários do intervalo `t = 1`.
2. **Execução física (`t`):** A chamada `env.step(actions)` aplica os comandos físicos dos equipamentos no intervalo `t`. As ações da bateria estacionária continuam a ser potências normalizadas em `[-1, 1]`.
3. **Liquidação financeira contratual (`t`):** Cada participante liquida a quantidade contratada `q_{i,t}` ao preço de fecho `p*_t`, enquanto qualquer desvio físico `e_{i,t} - q_{i,t}` é liquidado com a rede elétrica (`max(e_{i,t} - q_{i,t}, 0)` a `grid_import_price` e `max(q_{i,t} - e_{i,t}, 0)` a `grid_export_price`). Vender no mercado local sem exportar energia física (`q_{i,t} < 0` com `e_{i,t} >= 0`) origina assim recompra automática à tarifa de importação da rede.
4. **Avanço temporal e fecho para `t + 1`:** O CityLearn avança o relógio para `t + 1`, aplica eventuais eventos de topologia dinâmica e fecha o livro de ordens submetido em `step(actions)` entre os membros ativos, fixando `(p*_{t+1}, q_{i,t+1})`. As observações devolvidas por `step(actions)` expõem esse contrato para que o controlador ajuste o despacho físico durante `t + 1`.

### Codificação dos lances, curvas por patamares e observações

Quando `bid_levels` é `1` (predefinição), o CityLearn acrescenta `market_bid_quantity` em `[-1, 1]` e `market_bid_price` em `[0, 1]` às ações ativas de cada edifício. Definir `"bid_levels": K` (`K > 1`) acrescenta `market_bid_quantity_1`, `market_bid_price_1`, ..., `market_bid_quantity_K`, `market_bid_price_K`, permitindo submeter curvas por patamares de valor marginal (por exemplo, um patamar para excedente solar inflexível e outro para arbitragem da bateria):

- **Descodificação de quantidade:** `quantity_kwh = action_q * scale_kwh`, com valores positivos para compra (`> 0`) e negativos para venda (`< 0`). Por predefinição, `scale_kwh` é calculado automaticamente a partir da carga de ponta, potência fotovoltaica, potência de armazenamento e limites dos carregadores de cada edifício na duração do passo; defina `attributes.max_bid_quantity_kwh` para impor uma escala uniforme explícita.
- **Descodificação do preço-limite:** `limit_price = p_exp + action_p * (p_imp - p_exp)`, usando `market_next_grid_export_price` (`p_exp`) e `market_next_grid_import_price` (`p_imp`) do intervalo-alvo, alinhado com a grelha discreta `build_price_grid(p_imp, step=price_step, export_price=p_exp)`.
- **Regra de fecho:** `UniformDoubleAuction` compensa ordens opostas dentro do mesmo participante para impedir autotransação, maximiza o volume transacionado `min(D(p), S(p))`, desempata pelo menor desequilíbrio `|D(p) - S(p)|` e depois pelo índice central da grelha, satisfaz integralmente o lado curto e rateia o lado longo *pro-rata*.
- **Observações:** Em modo `flat`, cada edifício recebe `market_cleared_price`, `market_cleared_quantity_kwh`, `market_next_grid_import_price`, `market_next_grid_export_price`, `market_last_clearing_price` e `market_last_clearing_volume_kwh`. Em modo `entity`, o bundle `entity_market` expõe as colunas contratuais por edifício, o resumo ao nível `district` e `observations["meta"]["community_market"]` ([Interfaces](interfaces_flat_entity.md), [Referência de observações](observations_reference.md)).

### Equipas multi-edifício e proveniência física

Para agrupar vários edifícios num único portefólio licitador ou equipa, associe identificadores de participante a listas de edifícios em `attributes.participants`:

```json
{
  "community_market": {
    "enabled": true,
    "type": "uniform_double_auction",
    "attributes": {
      "price_step": 0.01,
      "bid_levels": 2,
      "grid_export_price": 0.04,
      "participants": {
        "team_alpha": ["Building_1", "Building_2"]
      }
    }
  }
}
```

Os edifícios não atribuídos participam individualmente. Dentro de um participante multi-edifício, as ordens são agregadas antes do fecho e os desvios opostos de entrega (`e_{m,t} - q_{m,t}`) compensam-se internamente entre membros da equipa antes de qualquer resíduo ir à rede, sem afetar os restantes participantes.

O CityLearn mantém a faturação financeira separada da proveniência física de energia e carbono. Enquanto a liquidação financeira valoriza contratos `q_{i,t}` e resíduos `e_{i,t} - q_{i,t}`, o autoconsumo solar e as emissões seguem apenas exportações e importações físicas realizadas `min(physical_export, physical_import)`. Vendas financeiras sem cobertura física nunca fabricam energia solar nem distorcem emissões de carbono, e `*_community_market_backed_export_total_kwh` mede quanta exportação local contratada teve entrega física ([Referência de KPIs](kpis_reference.md#mercado-comunitário)).

### Controlador de referência, recompensa e históricos

Use `citylearn.agents.baseline.RBCMarketPolicy` ([Referências](baselines.md#referências-baseadas-em-regras)) como controlador causal sem aprendizagem quando um mercado com lances está ativo, e `citylearn.reward_function.CostReward` para treinar agentes sobre a fatura elétrica liquidada. Durante ou após o episódio, consulte `env.community_market_clearing_history` (livros de ordens, curvas de procura e oferta, preços e volumes fechados) e `env.community_market_settlement_history` (custos liquidados por edifício, kWh locais/rede e poupanças face ao contrafactual):

```python
from citylearn.agents.baseline import RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.reward_function import CostReward

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": "uniform_double_auction",
    "attributes": {
        "price_step": 0.01,
        "bid_levels": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(
    schema,
    episode_time_steps=25,
    reward_function=CostReward,
    render_mode="none",
    random_seed=0,
)
try:
    agent = RBCMarketPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
    clearing_steps = len(env.community_market_clearing_history)
finally:
    env.close()
```

## Implementar um mecanismo de mercado personalizado

Tal como `reward_function` aceita qualquer subclasse de `RewardFunction`, `schema["community_market"]["type"]` aceita qualquer subclasse importável de `citylearn.market.MarketMechanism` (ou uma instância direta em Python).

### Contrato de `MarketMechanism`

Crie uma subclasse de `citylearn.market.MarketMechanism` (`uses_bids = True` por predefinição) para definir uma regra própria de licitação e fecho:

1. **`__init__(self, ..., **kwargs)`:** Receba os parâmetros específicos do mecanismo a partir de `community_market.attributes` e encaminhe `**kwargs` para `super().__init__(**kwargs)` para manter `bid_levels`, `grid_export_price`, `participants` e `max_bid_quantity_kwh` configuráveis no schema.
2. **`clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step) -> MarketClearingResult`:** Recebe os lances já convertidos para unidades físicas `[(quantity_kwh, limit_price_eur_per_kwh), ...]` por edifício ativo (`quantity_kwh > 0` para compra, `< 0` para venda) e devolve um `MarketClearingResult`:
   - `building_quantities_kwh` tem de conter valores finitos com soma nula entre `building_names` (`abs(sum(building_quantities_kwh.values())) <= 1e-6`). Devolva `MarketClearingResult.empty(building_names=building_names)` quando não houver transação.
   - Preencha `price` em mecanismos de preço uniforme. Quando compradores e vendedores liquidam a preços distintos (como em leilões *pay-as-bid* ou com comissão do operador), preencha `building_prices={building_name: price_eur_per_kwh}`; o CityLearn liquida cada edifício ao respetivo preço e regista o saldo líquido do operador em `district_cost_community_market_operator_balance_total_eur`.
   - Chame `self.resolve_participants(building_names)` se pretender suportar equipas multi-edifício configuradas em `attributes.participants`.
3. **Métodos opcionais:** Redefina `reset(self)` para limpar estado entre episódios, `price_bounds(self, grid_min, grid_max)` para estreitar os limites do espaço de observações quando os preços de fecho respeitam cotas conhecidas e `get_metadata(self)` para registar hiperparâmetros próprios nos manifestos exportados.

```python
from citylearn.agents.baseline import RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.market import MarketClearingResult, MarketMechanism
from citylearn.reward_function import CostReward


class MidpointAuction(MarketMechanism):
    def __init__(self, fee_eur_per_kwh=0.01, **kwargs):
        super().__init__(**kwargs)
        self.fee_eur_per_kwh = float(fee_eur_per_kwh)

    def clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step):
        names = [str(n) for n in building_names]
        midpoint = 0.5 * (
            sum(grid_import_prices[n] for n in names) / len(names)
            + sum(grid_export_prices[n] for n in names) / len(names)
        )
        buy_p = midpoint + 0.5 * self.fee_eur_per_kwh
        sell_p = midpoint - 0.5 * self.fee_eur_per_kwh
        buys = {n: sum(q for q, p in bids_by_building.get(n, ()) if q > 0 and p >= buy_p) for n in names}
        sells = {n: sum(-q for q, p in bids_by_building.get(n, ()) if q < 0 and p <= sell_p) for n in names}
        net_buy = {n: max(buys[n] - sells[n], 0.0) for n in names}
        net_sell = {n: max(sells[n] - buys[n], 0.0) for n in names}
        vol = min(sum(net_buy.values()), sum(net_sell.values()))
        if vol <= 1.0e-9:
            return MarketClearingResult.empty(building_names=names)
        b_fill = vol / sum(net_buy.values())
        s_fill = vol / sum(net_sell.values())
        quantities = {n: net_buy[n] * b_fill - net_sell[n] * s_fill for n in names}
        prices = {n: (buy_p if quantities[n] > 0 else sell_p if quantities[n] < 0 else midpoint) for n in names}
        return MarketClearingResult(
            price=midpoint,
            volume_kwh=vol,
            participant_quantities_kwh=dict(quantities),
            building_quantities_kwh=quantities,
            building_prices=prices,
        )


schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": MidpointAuction(fee_eur_per_kwh=0.01, bid_levels=1, grid_export_price=0.04),
}

env = CityLearnEnv(schema, episode_time_steps=25, reward_function=CostReward, render_mode="none", random_seed=0)
try:
    agent = RBCMarketPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
finally:
    env.close()
```

Para declarar o mesmo mecanismo num ficheiro `schema.json` autónomo, coloque a classe num módulo Python importável (por exemplo `my_project/markets.py`) e indique o caminho completo em `type`:

```json
{
  "community_market": {
    "enabled": true,
    "type": "my_project.markets.MidpointAuction",
    "attributes": {
      "fee_eur_per_kwh": 0.01,
      "bid_levels": 1,
      "grid_export_price": 0.04
    }
  }
}
```

Para um script completo executável com `UniformDoubleAuction` e suporte a equipas multi-edifício num `MarketMechanism` personalizado, consulte `examples/p2p_market_auction.py`.
