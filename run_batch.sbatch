#!/bin/bash
#SBATCH --job-name=FlightDelayML
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=45G
#SBATCH --time=30:00:00
#SBATCH --output=%j_spark_log.out

module purge
spack load miniconda3
eval "$(conda shell.bash hook)"
conda activate PysparkTFG

srun --export=ALL python main.py --algorithm all --trials 20 --spark-cores 16 --spark-memory 40g --table-format csv
