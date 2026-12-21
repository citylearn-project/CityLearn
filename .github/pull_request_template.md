<!-- Title of the pull request: type(scope): summary, for example "fix(battery): clamp the state of charge at 15 s steps". -->

## What this changes and why

<!-- The problem or the goal, and what you changed. -->

Related issue: <!-- "Fixes #123", "Related to #123" or "None" -->

## Does it change simulation results?

<!-- Write "No" for documentation, tests and tooling. If results, KPIs, observations, actions or schemas change on a bundled dataset, say what changes and which versioned setting keeps the earlier behaviour. -->

## How you checked it

<!-- The commands that you ran and their results. For a text fix, write "Read the changed page". Say so if you could not run a check. -->

## Checklist

Leave a box empty when it does not apply, and say why above.

For every pull request:

- [ ] The description says what changes and why.
- [ ] Every commit is signed off (`git commit -s`, or automatically when you edit on GitHub).
- [ ] The pull request covers one topic and leaves `docs/releases.md` and `docs/migration.md` untouched.
- [ ] If AI tools helped, I reviewed and verified every change myself.

If you changed code:

- [ ] A test covers the new behaviour or the bug fix.
- [ ] I ran the [checks for the type of change](https://github.com/citylearn-project/CityLearn/blob/master/docs/developer_guide.md#checks-by-type-of-change).
- [ ] I updated the documentation that describes what I changed, or none describes it.

The [contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#after-you-open-a-pull-request) explains what happens next.
