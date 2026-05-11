#!/bin/bash
#SBATCH -J weather
#SBATCH -A isu103
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH -t 01:00:00
#SBATCH -o job_%j.out
#SBATCH -e job_%j.err

INPUT="illinois_weather_records_2020_2025.csv"
TIMELOG="timing.csv"
OUTFILE="forecast_final.csv"

MAX_CORES=64

echo "processes,threads,total_cores,time_seconds" > "$TIMELOG"

for P in 1 2 4
do
    for T in 1 2 4 8 16 32 64
    do
        TOTAL=$((P * T))

        if [ $TOTAL -gt $MAX_CORES ]; then
            continue
        fi

        export OMP_NUM_THREADS=$T

        echo "Running: processes=$P threads=$T total_cores=$TOTAL"

        srun -n $P -c $T ./weather_ols_week "$INPUT" --threads $T --out "$OUTFILE" > run_tmp.log 2>&1

        EXIT_CODE=$?

        if [ $EXIT_CODE -ne 0 ]; then
            echo "Run failed: P=$P T=$T exit_code=$EXIT_CODE"
            cat run_tmp.log
            echo "$P,$T,$TOTAL,FAILED" >> "$TIMELOG"
            echo "----------------------------------------"
            continue
        fi

        PROGRAM_TIME=$(grep "Stations:" run_tmp.log | tail -1 | awk -F'Time: ' '{print $2}' | awk -F's' '{print $1}')

        echo "$P,$T,$TOTAL,$PROGRAM_TIME" >> "$TIMELOG"

        echo "Finished: P=$P T=$T Time=$PROGRAM_TIME seconds"
        echo "----------------------------------------"
    done
done

rm -f run_tmp.log

echo "All runs finished."
echo "Timing saved to: $TIMELOG"
echo "Only final prediction saved to: $OUTFILE"
echo "Only final HTML chart saved to: forecast_final.html"