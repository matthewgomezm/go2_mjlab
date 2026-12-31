# Attribution

The assets in this directory are converted from the datasets below. All of them are
licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).

## NVIDIA Corporation

From the [NVIDIA Physical AI SimReady Warehouse OpenUSD Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-SimReady-Warehouse-01)
and the [NVIDIA SimReady assets](https://huggingface.co/datasets/nvidia/simready-assets).

| Asset | Source file |
|---|---|
| `stairs` | `sm_warehouse_a01_h10m_straight90_01.usd` (stairs and railing only) |
| `pallet` | `SM_BlockPallet_A03_WoodNewA_01.usd` |
| `tall_pallet` | `Pallet_A1.usd` |
| `guard_rail` | `RampLong_A1.usd` |
| `slatted_pallet` | `sm_pallet_drum_wood_recycled_a06_01.usd` |

## Physicl

Asset by Physicl ([physicl.ai](https://physicl.ai)), CC BY 4.0, from
[physicl/simready-assets](https://huggingface.co/datasets/physicl/simready-assets).

| Asset | Source file |
|---|---|
| `fence` | `fence_d54e9441.usda` |
| `curb` | `concrete_paver_79371423.usda` |
| `stone` | `concrete_paver_d72a406a.usda` |
| `rubble` | `rubble_69ad2afd.usda` |
| `small_rubble` | `rubble_fbd981bb.usda` |
| `broken_concrete` | `rubble_b56c505f.usda` |
| `slab` | `hollow_core_slab_stack_9150768b.usda` (one slab) |
| `column` | `concrete_column_fc06df39.usda` |

## ForgeCAD

From [ForgeCAD/simready-assets](https://huggingface.co/datasets/ForgeCAD/simready-assets):
`balance_beam` is `balance_beam_set.usda`.

## UrbanVerse (UCLA VAIL)

From [UrbanVerse SimReady Validated](https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-SimReady-Validated).
Each model is by its original creator.

| Asset | Source | Original creator |
|---|---|---|
| `armored_truck` | `urbanverse_suv_1cb03f6e` | [max.akhil](https://sketchfab.com/3d-models/1cb03f6ef0cd4719af82d6fa61523855) |
| `broken_barrier` | `urbanverse_jersey_barrier_08a95af0` | [Minuit](https://sketchfab.com/3d-models/08a95af045504e7db072e2bbe99acbbc) |
| `compound_wall` | `urbanverse_fence_05d4120e` | [Eric Wallbank](https://sketchfab.com/3d-models/05d4120ea6c744058357551cf0514925) |
| `concrete_block` | `urbanverse_jersey_barrier_72b6c1b0` | [AdamKozakGrafika](https://sketchfab.com/3d-models/72b6c1b06a214c90b82c4d589f703a99) |
| `drum` | `urbanverse_barrel_or_bucket_c43874da` | [dfairfield](https://sketchfab.com/3d-models/c43874dae7eb4ecfa94b93988632f7c2) |
| `field_radio` | `urbanverse_control_cabinets_6ab04bbd` | [Kiiba](https://sketchfab.com/3d-models/6ab04bbde1624a0d8534b4db1b19f35c) |
| `old_barrier` | `urbanverse_jersey_barrier_97417263` | [renaud lapierre](https://sketchfab.com/3d-models/9741726369844ce0a080e33d71599b83) |
| `portal` | `urbanverse_gate_4d899788` | [Matthew_Games](https://sketchfab.com/3d-models/4d899788ce1d48f3a3136e43f894db5b) |
| `rusty_barrier` | `urbanverse_jersey_barrier_b3e3d306` | [Max](https://sketchfab.com/3d-models/b3e3d306ef2340dc809eae182a67dabd) |
| `wood_crate` | `urbanverse_barrel_or_bucket_c9c50046` | [armtoucher](https://sketchfab.com/3d-models/c9c50046b7f9418a8d375be8e3445104) |
| `wrecked_truck` | `urbanverse_pickup_truck_aa1ff58f` | [Krimzik](https://sketchfab.com/3d-models/aa1ff58f50ba4286b4e0c987824ed571) |

## Changes

Converted from USD to OBJ and MJCF by `scripts/convert_assets.py`, re-centered, textures
shrunk, materials simplified, some meshes reduced, and contact shapes rebuilt. The open
steps of `stairs` and the gaps between the top boards of `tall_pallet` were closed with
added panels.
