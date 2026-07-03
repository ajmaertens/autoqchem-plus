source /u/local/Modules/default/init/modules.sh
module load xtb/6.4.1
cd /u/scratch/m/maertens/aqp_runs/xtb_sp-1
xtb mol.xyz --sp --gfn 2 > engine_stdout.txt 2>&1
echo EXIT_CODE=$? > STATUS
