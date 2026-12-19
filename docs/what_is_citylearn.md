# What is CityLearn?

**CityLearn is an open-source simulator for developing and comparing the
controllers that manage energy in buildings and communities.**

It gives every controller the same community, the same information and the
same indicators, so that the result of one study can be compared with the
result of another.

![CityLearn in three steps: describe a community, let your controller act at every time step, and compare the results with a reference controller.](../assets/images/citylearn-three-steps.svg)

You need no hardware, no building model and no data of your own to begin.
CityLearn includes public communities that are ready to run, and a first
simulation takes a few lines of Python.

## Why CityLearn exists

Buildings now produce, store and shift energy. Solar panels, batteries, heat
pumps and electric vehicles can lower the bills, the emissions and the peaks on
the grid, but only when something decides, at every moment, what each device
does. That something is the controller.

Controllers are hard to compare. Each study tends to use its own buildings,
its own data and its own measure of success. A low bill can also hide a car
that left without charge or a room that was too warm.

CityLearn is the common ground. It offers the same communities to everyone,
one interface for every kind of controller, and indicators that report the
service given to people next to the energy and the cost. The aim is that a
controller can be developed, tested under difficult conditions and compared in
the open before it reaches a real building.

## What you can do with it

- **Develop a controller.** Write a few rules, an optimiser or a reinforcement
  learning agent, with one agent for the whole community or one for each
  building.
- **Compare it.** Measure it against a reference controller and against other
  methods, on the same community and with the same indicators.
- **Test it under difficult conditions.** Add missing data, equipment that
  fails, members that join or leave, connection limits and requests from the
  grid.
- **Teach and learn.** Use ready communities and notebooks in a course on
  energy systems or on reinforcement learning.

## What CityLearn is, and what it is not

| CityLearn is | CityLearn is not |
|---|---|
| A [Gymnasium](https://gymnasium.farama.org/) environment. It works with reinforcement learning libraries and with any controller written in Python. | A controller or an energy management product. It includes reference controllers, and you bring your own. |
| A simulator of communities at the level of buildings and devices. Its core runs alone in Python, with no other simulator to install. | A detailed building-physics tool. The demand of each building comes from data, and simple models describe the devices and the indoor temperature. |
| A way to apply connection limits to each building and to the community. | A model of the electrical network. It does not calculate voltages or power flow. |
| A set of indicators and a scorecard that measure every controller in the same way. | A source of exact bills for a real building. Its results serve to compare controllers. |

## How it works: one loop

![The control loop: the controller receives observations and a reward from the community, answers with actions, and CityLearn moves the community one time step forward.](../assets/images/citylearn-control-loop.svg)

A whole simulation is one short loop:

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

## What a community can contain

![A CityLearn community: controllers, buildings, solar panels, storage, electric vehicles, electrical limits, demand response and KPIs.](../assets/images/citylearn-v3-overview.png)

Every community has buildings, and every building has its own demand for
electricity, heating, cooling and hot water. Around the buildings you choose
which devices exist and which of them your controller commands.

| Part | Examples |
|---|---|
| Thermal systems | Heat pumps, electric heaters, and tanks that store heat, cold or hot water |
| Generation and storage | Solar panels and batteries |
| Mobility | Electric vehicles and their chargers |
| Flexible appliances | Appliances whose cycle can start later, within a deadline |

A simple community needs nothing else. Each feature below is a switch in the
*schema*, the file that describes the community, and you turn on only what
your study needs.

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
[LF Energy](https://lfenergy.org/projects/citylearn/) project. The
[publications page](https://www.citylearn.net/publications.html) lists the
papers that describe it and the studies that use it.

## Start here

| Step | What you do |
|---|---|
| 1. [Install CityLearn](https://www.citylearn.net/installation.html) | One command. |
| 2. [Run your first simulation](https://www.citylearn.net/quickstart.html) | One day of a public community, and its results. |
| 3. Understand what you ran | The observations, the actions and the indicators of that day. |
| 4. Change the community | Choose buildings, add a battery, turn a feature on. |
| 5. Write your own controller | Replace the reference controller with yours. |
| 6. Compare the results | Read the scorecard next to the reference. |
