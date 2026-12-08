"""Generate reproducible scheduling instances from cleaned building records."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'instances'
PARAMETER_SEED = 42
SAMPLING_SEEDS = (101, 102, 103)
SIZES = (10, 20, 50, 100, 200, 314)
CAPACITY_PERCENT = {'low': 10, 'medium': 20, 'high': 30}


def crew_count(n, scenario):
    # Exact integer ceiling avoids floating-point rounding errors.
    return (CAPACITY_PERCENT[scenario] * n + 99) // 100


def generate_parameters():
    data = pd.read_csv(ROOT / 'cleaned_ll11_buildings.csv', dtype={'BIN': str})
    data = data.sort_values('BIN').reset_index(drop=True)
    assert len(data) == 314 and data['BIN'].is_unique
    assert data[['BIN', 'shed_length_sum_ft', 'age_max_days', 'development']].notna().all().all()
    assert data['shed_length_sum_ft'].gt(0).all()
    assert data['age_max_days'].ge(0).all()
    rng = np.random.default_rng(PARAMETER_SEED)
    data['w'] = data['shed_length_sum_ft']
    data['a'] = data['age_max_days']
    data['p'] = rng.integers(6, 19, size=len(data))
    data['r'] = rng.integers(0, 13, size=len(data))
    data['d'] = 1
    assert data['p'].between(6, 18).all()
    assert data['r'].between(0, 12).all()
    return data


def save_instance(data, name, experiment, scenario, seed=None):
    jobs = data.sort_values('BIN').reset_index(drop=True).copy()
    n = len(jobs)
    assert n > 0 and jobs['BIN'].is_unique
    m = crew_count(n, scenario)
    # Integer form of the planning horizon in the report.
    H = int(jobs['r'].max()) + (int(jobs['p'].sum()) + (m - 1) * int(jobs['p'].max())) // m
    assert (jobs['r'] + jobs['p'] <= H).all()
    jobs.insert(0, 'job_id', np.arange(1, n + 1))
    jobs['m'] = m
    jobs['H'] = H
    jobs = jobs[['job_id', 'BIN', 'development', 'borough', 'w', 'a', 'p', 'r', 'd', 'm', 'H', 'shed_length_max_ft']]
    path = OUT / f'{name}.csv'
    jobs.to_csv(path, index=False)
    return {'instance_id': name, 'experiment': experiment, 'sampling_seed': seed,
            'parameter_seed': PARAMETER_SEED, 'capacity_scenario': scenario,
            'n': n, 'm': m, 'H': H, 'file': path.name}


def main():
    OUT.mkdir(exist_ok=True)
    data = generate_parameters()
    data.to_csv(OUT / 'building_parameters.csv', index=False)
    manifest = []
    # Three nested samples, with the full population saved only once.
    for seed in SAMPLING_SEEDS:
        order = np.random.default_rng(seed).permutation(len(data))
        for n in SIZES[:-1]:
            manifest.append(save_instance(data.iloc[order[:n]], f'scale_n{n}_s{seed}',
                                          'scalability', 'medium', seed))
    manifest.append(save_instance(data, 'scale_n314_full', 'scalability', 'medium'))
    # Same building parameters under all three capacity scenarios.
    marlboro = data[data['development'].str.strip().str.upper().eq('MARLBORO')]
    assert len(marlboro) == 14, f'Expected 14 MARLBORO buildings, got {len(marlboro)}'
    for scenario in CAPACITY_PERCENT:
        manifest.append(save_instance(marlboro, f'marlboro_{scenario}', 'case_study', scenario))
    summary = pd.DataFrame(manifest)
    summary['sampling_seed'] = summary['sampling_seed'].astype('Int64')
    summary.to_csv(OUT / 'instance_manifest.csv', index=False)
    print(summary.to_string(index=False))
    print(f'\nGenerated {len(summary)} instances in {OUT}')
    print(data[['w', 'a', 'p', 'r']].describe().round(2))


if __name__ == '__main__':
    main()
