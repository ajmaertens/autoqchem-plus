-- ============================================================================
-- Views that make the DFT-vs-MLIP benchmark track a one-liner.
-- The versioned `method` entity is what lets these joins exist.
-- ============================================================================

-- Boltzmann-weighted global descriptor per (molecule, method).
CREATE OR REPLACE VIEW v_global_descriptor_boltzmann AS
SELECT cal.molecule_id,
       cal.method_id,
       d.name        AS descriptor,
       sum(d.value * cf.boltzmann_weight)
         / NULLIF(sum(cf.boltzmann_weight), 0) AS boltzmann_value
FROM descriptor d
JOIN conformer   cf  ON cf.id = d.conformer_id
JOIN calculation cal ON cal.id = cf.calculation_id
WHERE d.scope = 'global'
GROUP BY cal.molecule_id, cal.method_id, d.name;

-- Head-to-head: same molecule + descriptor computed under a DFT method vs an MLIP method.
-- Parameterize the two method_ids in the query; this view exposes the shape.
CREATE OR REPLACE VIEW v_method_pairs AS
SELECT m1.kind AS kind_a, m1.id AS method_a,
       m2.kind AS kind_b, m2.id AS method_b
FROM method m1
CROSS JOIN method m2
WHERE m1.id < m2.id;

-- Coverage: how many molecules have BOTH a DFT and an MLIP calculation (benchmark set size).
CREATE OR REPLACE VIEW v_benchmark_coverage AS
SELECT count(DISTINCT dft.molecule_id) AS molecules_with_both
FROM calculation dft
JOIN method mdft ON mdft.id = dft.method_id AND mdft.kind = 'dft' AND dft.status = 'done'
JOIN calculation mlip ON mlip.molecule_id = dft.molecule_id AND mlip.status = 'done'
JOIN method mml ON mml.id = mlip.method_id AND mml.kind = 'mlip';
