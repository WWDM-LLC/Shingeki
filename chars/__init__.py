"""The characters: Survey Corps proportions, costumes, palettes and head lanes, registered into the engine.

Eren Yeager, Mikasa Ackerman, Levi Ackerman: the brown jacket, the green cloak of the
Wings of Freedom, the white shirt, the ODM harness.
"""
from aot import body as _B, pose as _P

# ---- materials: (light, base, shadow, deep)
_B.MATS.update(
    skin=('#f6dcbc', '#e6bc90', '#c08a62', '#875740'),
    skin_m=('#f2d4b4', '#e0b489', '#b5805c', '#7d503c'),
    jacket=('#9a8a68', '#7a6a4c', '#574a34', '#372e20'),
    jacket_d=('#7a6c50', '#5e5038', '#423826', '#2a2216'),
    cloak=('#54604a', '#3e4a38', '#2c3628', '#1a2218'),
    cloak_d=('#3e4a38', '#2c3628', '#1e261a', '#121810'),
    shirt=('#f2eee2', '#dcd6c6', '#b2a992', '#7a7262'),
    trouser=('#6c5c46', '#544634', '#3a3022', '#241c12'),
    boot=('#3c2e24', '#2c2018', '#1c140e', '#100c08'),
    belt=('#4a3a2c', '#382c20', '#241c14', '#16100a'),
    strap=('#5a4632', '#463626', '#2e2218', '#1c140e'),
    steel=('#8a94a2', '#5e6874', '#3a424e', '#20262e'),
    steel_d=('#6a7482', '#464e5a', '#2c323c', '#181c22'),
    canister=('#7a828e', '#525a66', '#343a44', '#1e2228'),
    hair_e=('#7a5636', '#64442a', '#422c1a', '#2a1c10'),
    hair_m=('#20202e', '#16161f', '#0c0c12', '#060608'),
    hair_l=('#24242e', '#181820', '#0e0e14', '#07070a'),
    scarf=('#c83a3a', '#a82828', '#7c1c1c', '#501212'),
    blade=('#c8d2dc', '#9aa6b2', '#6a7480', '#3a424c'),
    emblem_b=('#3e6a96', '#2c5078', '#1c3856', '#102236'),
    emblem_w=('#e8e8e4', '#cacad0', '#989aa4', '#60626c'),
    titan_skin=('#e8d4bc', '#d4b898', '#a88468', '#785840'),
    titan_mus=('#c8584a', '#a83828', '#7c2018', '#4c1210'),
    titan_mus2=('#d8685a', '#b84838', '#8c2c20', '#5c1812'),
    titan_hair=('#3a2c20', '#2c2018', '#1c1410', '#100c08'),
)

# ---- proportions (fractions of height H)
_P.CHAR_BODY.update(
    eren=dict(H=1.70, heads=7.0, sw=.118, limb=1.04, chest=1.0, waist=.98, neck=1.0, muscle=.42),
    mikasa=dict(H=1.62, heads=6.9, sw=.110, limb=1.02, chest=.97, waist=1.0, neck=.98, muscle=.40),
    levi=dict(H=1.60, heads=6.9, sw=.114, limb=1.03, chest=1.0, waist=.96, neck=1.0, muscle=.55),
    titan=dict(H=3.2, heads=6.4, sw=.135, limb=1.06, chest=1.12, waist=1.02, neck=1.02, muscle=.85, hw=.056),
    colossal=dict(H=6.0, heads=6.2, sw=.150, limb=1.10, chest=1.20, waist=1.06, neck=1.06, muscle=1.0, hw=.062),
)

# ---- costume specs
_B.SPEC.update(
    eren=dict(top='sc', bottom='trouser', shoe='boot', skin='skin', cloth='jacket', pants='trouser', under='shirt', collar='shirt',
              belt='belt', hair='hair_e', cloak=True, gear=True, sword=True),
    mikasa=dict(top='sc', bottom='trouser', shoe='boot', skin='skin_m', cloth='jacket', pants='trouser', under='shirt', collar='shirt',
                belt='belt', hair='hair_m', cloak=True, gear=True, sword=True, scarf=True),
    levi=dict(top='sc', bottom='trouser', shoe='boot', skin='skin_m', cloth='jacket', pants='trouser', under='shirt', collar='shirt',
              belt='belt', hair='hair_l', cloak=True, gear=True, sword=True),
    titan=dict(top='bare', bottom='bare', shoe='bare', skin='titan_skin', cloth='titan_skin', hair='titan_hair'),
    colossal=dict(top='bare', bottom='bare', shoe='bare', skin='titan_mus', cloth='titan_mus', hair='titan_hair'),
)
