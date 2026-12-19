# What is CityLearn?

**CityLearn is an open-source simulation environment for developing and
benchmarking the control of energy in buildings and communities.**

It began as a Gymnasium environment for multi-agent reinforcement learning in
demand response. Today it serves every kind of controller, from simple rules
and model predictive control to reinforcement learning, and every scale: one
device, one building, a community of buildings or several communities at once.

![CityLearn in three steps: describe a community, let your controller act at every time step, and compare the results with a reference controller.](../assets/images/citylearn-three-steps.svg)

You need no hardware, no building model and no data of your own to begin.
CityLearn includes public communities that are ready to run, and a first
simulation takes a few lines of Python.

## Why CityLearn exists

![Buildings with flexible energy equipment exchange demand and price signals with the power grid, and can coordinate with each other.](../assets/images/dr.jpg)

Districts and cities have periods of high demand for electricity, which raise
electricity prices and the cost of the power networks. Buildings can help.
With storage, heat pumps, solar panels and electric vehicles, they can shift,
reduce and flatten their demand, respond to prices and coordinate with their
neighbours. Something has to decide, at every moment, what each device does.
That something is the controller.

A major challenge is to compare controllers. Each study tends to use its own
buildings, its own data and its own measure of success, and a low bill can
hide a car that left without charge or a room that was too warm.

CityLearn standardises the evaluation, so that different algorithms can be
compared with each other. It offers the same communities to everyone, one
interface for every kind of controller, and indicators that report the service
given to people next to the energy, the cost and the emissions.

## From one device to several communities

You choose the scale of the problem. The same environment and the same
indicators serve all of them.

| Scale | What you control |
|---|---|
| One device | A battery, a charger or a heat pump in one building. |
| One building | All the devices of a home or of an office. |
| A community | Many buildings together, with one controller for each building or one for all. |
| Several communities | Communities that run side by side, each with its own members and rules. |

## Any kind of controller

A controller is anything that turns observations into actions.

- **Rules.** A few `if` conditions on the hour, the price or the state of
  charge.
- **Optimisation.** Model predictive control and other methods that plan
  ahead with forecasts.
- **Reinforcement learning.** One agent or many, trained with your own code
  or with a library such as Stable-Baselines3 or RLlib.

CityLearn includes reference controllers, among them a business-as-usual
controller, rule-based controllers and the SAC and MARLISA agents, so that
your controller always has something to be compared with.

## How it works: one loop

![The control loop: the controller receives observations and a reward from the community, answers with actions, and CityLearn moves the community one time step forward.](../assets/images/citylearn-control-loop.svg)

CityLearn follows the [Gymnasium](https://gymnasium.farama.org/) interface, so
a whole simulation is one short loop:

1. Your controller receives the **observations**, such as the hour, the
   weather, the prices and the state of each device, and a **reward**, a number
   that says how good the last step was.
2. It answers with **actions**: charge this battery, slow down that charger,
   cool this building in advance.
3. CityLearn moves the community one **time step** forward, an hour or fifteen
   minutes for example.

The loop repeats until the period that you chose ends. CityLearn then computes
the **KPIs**, the indicators that summarise the run, for every building and
for the whole community.

## Inside a building

![One building in CityLearn: its thermal and electrical devices, the flows of energy between them, and the observations and actions exchanged with the controller.](../assets/images/environment.jpg)

Every building has its own demand for electricity, space cooling, space
heating and domestic hot water. Heat pumps and electric heaters supply the
thermal demand, and thermal storage shifts part of that supply in time. Around
them you choose which devices exist and which of them your controller
commands.

| Part | Examples |
|---|---|
| Thermal systems | Heat pumps, electric heaters, and tanks that store heat, cold or hot water |
| Generation and storage | Solar panels and batteries |
| Mobility | Electric vehicles and their chargers |
| Flexible appliances | Appliances whose cycle can start later, within a deadline |

## What a community can do

![A CityLearn community: controllers, buildings, solar panels, storage, electric vehicles, electrical limits, demand response and KPIs.](../assets/images/citylearn-v3-overview.png)

A collection of buildings makes up a community. A simple community needs
nothing else. Each feature below is a switch in the *schema*, the file that
describes the community, and you turn on only what your study needs.

| Feature | What it gives you |
|---|---|
| [Energy sharing](feature_energy_sharing.md) | Neighbours use the surplus of each other before the grid, and the bills show the saving. |
| Peer-to-peer market | Controllers bid prices and quantities, and a market sets the local price. |
| Electrical limits | Each building and the community have a connection limit, by phase. |
| Demand response | The grid asks the community to reduce or shift its use, and the response is measured. |
| Faults | Sensors lose data and equipment fails, so you can test how a controller copes. |
| Changing members | Buildings and devices join or leave during the run. |
| Several communities | More than one community runs at the same time, each with its own rules. |

The [features page](features.md) describes every one of them.

## A note on words

This documentation says *community* for any group of buildings that CityLearn
simulates together: a street, a neighbourhood, a district, a campus or a
renewable energy community. Earlier versions said *district*, and the names of
the indicators still do. For example, `district_cost_total_control_eur` is the
cost of the whole community.

## The project

CityLearn is open source under the MIT license and it is an
[LF Energy](https://lfenergy.org/projects/citylearn/) project. It is listed in
the [Digital Public Goods Alliance Registry](https://digitalpublicgoods.net/registry/)
and contributes to the United Nations Sustainable Development Goals 7
(affordable and clean energy), 11 (sustainable cities and communities) and 13
(climate action).

The [publications page](https://www.citylearn.net/publications.html) lists the
papers that describe CityLearn and the studies that use it.

## Start here

| Step | What you do |
|---|---|
| 1. [Install CityLearn](https://www.citylearn.net/installation.html) | One command. |
| 2. [Run your first simulation](https://www.citylearn.net/quickstart.html) | One day of a public community, and its results. |
| 3. Understand what you ran | The observations, the actions and the indicators of that day. |
| 4. Change the community | Choose buildings, add a battery, turn a feature on. |
| 5. Write your own controller | Replace the reference controller with yours. |
| 6. Compare the results | Read the scorecard next to the reference. |
