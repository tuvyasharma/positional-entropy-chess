set -u
# usage: bash run_all.sh <games_dir> <rows_dir>
G=$(realpath "${1:-games}"); RW=$(realpath "${2:-rows}")
cd "$(dirname "$0")"
C14="blitz_1100-1300,blitz_1300-1500,blitz_1500-1700,blitz_1700-1900,blitz_1900-2100,blitz_2100-2300,blitz_2300-2500,rapid_1100-1300,rapid_1300-1500,rapid_1500-1700,rapid_1700-1900,rapid_1900-2100,rapid_2100-2300,rapid_2300-2500"
export CELLS=$C14
: > table14.jsonl
for c in ${C14//,/ }; do python3 analyse_d18.py $G $RW $c 2000 >> table14.jsonl 2>>run.err; echo "table $c" ; done
python3 regression_d18.py $G $RW reg14.csv > reg14.txt 2>>run.err; echo regression
python3 pooled14.py $G $RW > pooled14.txt 2>>run.err; echo pooled
python3 partial14.py $G $RW > partial14.log 2>>run.err; echo partial
echo ALLDONE
