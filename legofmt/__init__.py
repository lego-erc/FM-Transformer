"""Flow-matching generator of events: one incoming particle in a cuboid of material, its outgoing particles and E_dep.

Two trained models generate an event. The multiplicity model (``multiplicity``) samples the number of outgoing particles
of each species, the flow (``cfm.flow.Flow``) generates their tokens and the E_dep token, and
``main.generate.GenerateOut`` runs the two in sequence.

```
numerics.py, rng.py, optimizers.py     safe math, noise keyed on the events, Muon and the schedules
data/struct.py                         an event as tokens: the layout of the prefix, the masks, ``DataStruct``
geometry/                              the token's manifold, the cuboid's symmetries and its surface, the zooms
compat.py                              older checkpoints and configs, the patches to x-transformers
data/       scales.py                  the energy scales: MeV <-> the tokens' [0, 1]
            write/  load/              events -> tokens, once; the training batches
config.py, config_checks.py            the YAML config, completed; the rules it must keep
trainable.py                           what the LightningModules share: the optimizer, the loaders

base/                                  x_0: the prior of the outgoing tokens and of E_dep, its head, its fit; the OT
                                       coupling to the data
cfm/        loss.py                    the loss
            flow_map.py                the flow-map loss: large steps learned from small ones
            path_sampler.py            the path from x_0 to an event
            state.py                   the state that a solve moves, tokens and latent, and the field on a batch
            project_model.py           the field, from the network (cfm_trafo_x.py) to the tangent space; the network
                                       reads the time through event_cond.py, energies in MeV through energy_embed.py,
                                       the scalars through cond_pool.py, a layered stack through geom_encoder.py
            edep_ae.py                 the E_dep layers as latents, and back
            frame.py                   the frame the flow learns in: the canonical frame, the zooms
            ode.py, solvers.py         the ODE: its steps, the solve of a batch
            bucketing.py, packing.py   the length each event runs at; packed rows
            flow.py                    ``Flow``: the parts above, one model
multiplicity/                          the counts: ``MultModelBase``, its two kinds, their training
metrics/                               generated against true events: MMD, Wasserstein distance

main/       train_step.py, modules.py  ``LEGOLtng``: ``Flow`` with its training step, its data and optimizer
            val_metrics.py             the metrics of a validation check
            generate.py                ``GenerateOut``: both models, from an incoming particle to an event in MeV
            checkpoint.py              a training run's weights <-> the flow's checkpoint
viz/                                   corner plots
legacy/                                superseded options that old checkpoints and configs still name, reached by the
                                       lines marked ``# legacy`` or as a base class
```

The left column is in the order of the imports: a module imports only from its own entry and the ones above it, and from
``legacy/`` for its ``# legacy`` lines (``tests/test_layering.py``). Start with ``data/struct.py``: its names for the
parts of an event (``_F``, ``_M``, ``DataStruct``) are used everywhere.

Two packages build on this one and are named in some docstrings, as they read a model's attributes by name:
``lego_eval`` evaluates the models, ``lego-macro`` chains them through a larger volume.
"""
