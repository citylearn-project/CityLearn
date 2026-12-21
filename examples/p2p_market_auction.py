"""Step-ahead peer-to-peer double auction and custom market mechanism example."""

from citylearn.agents.baseline import RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.market import MarketClearingResult, MarketMechanism
from citylearn.reward_function import CostReward


class MidpointSpreadAuction(MarketMechanism):
    """Custom bid-based mechanism clearing eligible orders around the tariff midpoint."""

    uses_bids = True

    def __init__(self, operator_fee_eur_per_kwh=0.0, **kwargs):
        super().__init__(**kwargs)
        self.operator_fee_eur_per_kwh = max(float(operator_fee_eur_per_kwh), 0.0)

    def clear(
        self,
        *,
        bids_by_building,
        grid_import_prices,
        grid_export_prices,
        building_names,
        time_step,
    ):
        del time_step
        names = [str(name) for name in building_names]
        if not names:
            return MarketClearingResult.empty()

        mean_import = sum(float(grid_import_prices[name]) for name in names) / len(names)
        mean_export = sum(float(grid_export_prices[name]) for name in names) / len(names)
        midpoint = 0.5 * (mean_import + mean_export)
        half_fee = 0.5 * self.operator_fee_eur_per_kwh
        buy_price = min(mean_import, midpoint + half_fee)
        sell_price = max(mean_export, midpoint - half_fee)
        if buy_price < sell_price:
            return MarketClearingResult.empty(building_names=names)

        participants = self.resolve_participants(names)
        buy_demand = {}
        sell_supply = {}
        member_buy = {name: 0.0 for name in names}
        member_sell = {name: 0.0 for name in names}
        for pid, members in participants.items():
            raw_buy = 0.0
            raw_sell = 0.0
            for name in members:
                for qty_kwh, limit_price in bids_by_building.get(name, ()):
                    if qty_kwh > 0.0 and limit_price >= buy_price:
                        member_buy[name] += float(qty_kwh)
                        raw_buy += float(qty_kwh)
                    elif qty_kwh < 0.0 and limit_price <= sell_price:
                        member_sell[name] += float(-qty_kwh)
                        raw_sell += float(-qty_kwh)
            net = raw_buy - raw_sell
            buy_demand[pid] = max(net, 0.0)
            sell_supply[pid] = max(-net, 0.0)

        total_buy = sum(buy_demand.values())
        total_sell = sum(sell_supply.values())
        volume_kwh = min(total_buy, total_sell)
        if volume_kwh <= 1.0e-9:
            return MarketClearingResult.empty(building_names=names, participant_ids=list(participants))

        buy_fill = volume_kwh / total_buy
        sell_fill = volume_kwh / total_sell
        participant_quantities = {}
        building_quantities = {name: 0.0 for name in names}
        building_prices = {}
        for pid, members in participants.items():
            if buy_demand[pid] > 0.0:
                q_pid = buy_demand[pid] * buy_fill
                participant_quantities[pid] = q_pid
                denom = sum(member_buy[m] for m in members)
                for m in members:
                    share = (member_buy[m] / denom) if denom > 0.0 else (1.0 / len(members))
                    building_quantities[m] = q_pid * share
                    building_prices[m] = buy_price
            elif sell_supply[pid] > 0.0:
                q_pid = -sell_supply[pid] * sell_fill
                participant_quantities[pid] = q_pid
                denom = sum(member_sell[m] for m in members)
                for m in members:
                    share = (member_sell[m] / denom) if denom > 0.0 else (1.0 / len(members))
                    building_quantities[m] = q_pid * share
                    building_prices[m] = sell_price
            else:
                participant_quantities[pid] = 0.0
                for m in members:
                    building_prices[m] = midpoint

        return MarketClearingResult(
            price=midpoint,
            volume_kwh=volume_kwh,
            participant_quantities_kwh=participant_quantities,
            building_quantities_kwh=building_quantities,
            building_prices=building_prices,
        )


def run_uniform_double_auction(episode_time_steps=25):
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
        episode_time_steps=episode_time_steps,
        interface="entity",
        reward_function=CostReward,
        reward_function_kwargs={},
        render_mode="none",
        random_seed=0,
    )
    try:
        agent = RBCMarketPolicy(env)
        observations, info = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            actions = agent.predict(observations)
            observations, rewards, terminated, truncated, info = env.step(actions)
        kpis = env.evaluate_v2(include_business_as_usual=False)
        selected = [
            "district_community_market_clearing_rate_ratio",
            "district_community_market_traded_volume_total_kwh",
            "district_cost_community_market_savings_total_eur",
        ]
        print(kpis.loc[kpis["cost_function"].isin(selected), ["cost_function", "value"]].to_string(index=False))
        return kpis, env.community_market_clearing_history
    finally:
        env.close()


def run_custom_mechanism(episode_time_steps=25, operator_fee_eur_per_kwh=0.01):
    schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
    schema["community_market"] = {
        "enabled": True,
        "type": MidpointSpreadAuction(
            operator_fee_eur_per_kwh=operator_fee_eur_per_kwh,
            bid_levels=1,
            grid_export_price=0.04,
        ),
    }
    env = CityLearnEnv(
        schema,
        episode_time_steps=episode_time_steps,
        interface="entity",
        reward_function=CostReward,
        reward_function_kwargs={},
        render_mode="none",
        random_seed=0,
    )
    try:
        agent = RBCMarketPolicy(env)
        observations, info = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            observations, _, terminated, truncated, _ = env.step(agent.predict(observations))
        kpis = env.evaluate_v2(include_business_as_usual=False)
        selected = [
            "district_community_market_traded_volume_total_kwh",
            "district_cost_community_market_operator_balance_total_eur",
        ]
        print(kpis.loc[kpis["cost_function"].isin(selected), ["cost_function", "value"]].to_string(index=False))
        return kpis
    finally:
        env.close()


if __name__ == "__main__":
    run_uniform_double_auction()
    run_custom_mechanism()
