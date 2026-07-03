#!/bin/bash
#$ -N xtb_sp
#$ -l h_rt=00:10:00,h_data=4G
#$ -cwd
#$ -j y
#$ -o job.sge.out
bash -l /u/scratch/m/maertens/aqp_runs/xtb_sp-1/run_inner.sh
