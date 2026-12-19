# What is CityLearn?

CityLearn is a simulator of the energy of a neighbourhood. You describe a
community of buildings, with their solar panels, batteries, heat pumps and
electric vehicles, and you write the controller that decides what each device
does. CityLearn runs the community through time and tells you what happened:
how much energy came from the grid, what it cost, how much carbon it emitted,
whether the rooms stayed comfortable and whether the cars left charged.

It exists so that control methods can be compared fairly. Everyone runs the
same communities, receives the same information and is measured with the same
indicators.

CityLearn is open source, written in Python, and it is an
[LF Energy](https://lfenergy.org/projects/citylearn/) project.

![A CityLearn community: controllers, buildings, solar panels, storage, electric vehicles, electrical limits, demand response and KPIs.](../assets/images/citylearn-v3-overview.png)

## The idea in one loop

CityLearn follows the [Gymnasium](https://gymnasium.farama.org/) interface,
the standard of reinforcement learning, so a whole simulation is one short
loop:

1. Your controller receives the **observations**: the hour, the weather, the
   prices, the state of each battery and so on.
2. It answers with **actions**: charge this battery, slow down that charger,
   cool this building in advance.
3. CityLearn moves the community one **time step** forward, an hour or fifteen
   minutes for example. It returns the new observations and a **reward**, a
   number that says how good the step was.

The loop repeats until the period that you chose ends. CityLearn then computes
the **KPIs**, the indicators that summarise the run, and compares them with
what would have happened without your controller.

A controller is anything that turns observations into actions. It can be a few
`if` rules, an optimiser, or a reinforcement learning agent trained with a
library such as Stable-Baselines3 or RLlib.

## What a community is made of

Every community has buildings, and every building has its own demand for
electricity, heating, cooling and hot water. Around the buildings you choose
which devices exist and which of them your controller commands.

| Part | Examples |
|---|---|
| Thermal systems | Heat pumps, electric heaters, and tanks that store heat, cold or hot water |
| Generation and storage | Solar panels and batteries |
| Mobility | Electric vehicles and their chargers |
| Flexible appliances | Appliances whose cycle can start later, within a deadline |

A file called the *schema* describes all of this. CityLearn includes public
communities that are ready to run, so you write a schema only when you want a
community of your own.

## What you can turn on

A simple community needs none of the features below. Each one is a switch in
the schema, and you turn on only what your study needs.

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

## What you get at the end

Every run ends with a table of KPIs for each building and for the community:
energy, cost, emissions, peaks, comfort and the service given to electric
vehicles. The [scorecard](scorecard.md) is the short version, with the
indicators to read first. The table also gives the result of the same
community under a simple reference controller, so you see at once whether
your controller did better.

## Who uses it

Researchers use CityLearn to develop and compare controllers, lecturers and
students use it to learn about energy systems and reinforcement learning, and
the CityLearn Challenge has used it as its competition environment. The
[publications page](https://www.citylearn.net/publications.html) lists the
studies.

## Next step

[Install CityLearn](https://www.citylearn.net/installation.html), which takes
one command.
