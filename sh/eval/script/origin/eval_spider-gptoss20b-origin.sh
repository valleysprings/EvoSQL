#!/bin/bash
echo "Evaluating Spider dataset..."

MODES=("dev" "test")

for MODE in "${MODES[@]}"; do

    if [ "$MODE" = "dev" ]; then
        DB=../../../../data/Spider/database
        PRED_SQL=../../../../results/spiderdev-dp-gptoss20b_origin-generated_sql.json
        GOLD_SQL=../../../../data/Spider/dev_gold.sql
        TABLE=../../../../data/Spider/tables.json
    elif [ "$MODE" = "test" ]; then
        DB=../../../../data/Spider/test_database
        PRED_SQL=../../../../results/spidertest-dp-gptoss20b_origin-generated_sql.json
        GOLD_SQL=../../../../data/Spider/test_gold.sql
        TABLE=../../../../data/Spider/test_tables.json
    else
        echo "Only support dev or test mode for Spider"
        exit 1
    fi

    ETYPE=all
    PLUG_VALUE=false
    KEEP_DISTINCT=false
    PROGRESS_BAR_FOR_EACH_DATAPOINT=false
    SAVE_DIR=spider

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode greedy_search \
        --save_pred_sqls False \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-gre.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode major_voting \
        --save_pred_sqls False \
        --sampling_num 4 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-4.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode major_voting \
        --save_pred_sqls False \
        --sampling_num 8 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-8.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode major_voting \
        --save_pred_sqls False \
        --sampling_num 16 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-16.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode pass_at_k \
        --save_pred_sqls False \
        --k 1 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-pass@1.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode pass_at_k \
        --save_pred_sqls False \
        --k 4 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-pass@4.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode pass_at_k \
        --save_pred_sqls False \
        --k 8 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-pass@8.log 2>&1 < /dev/null &

    nohup python ../../../../src/evaluation_spider_post.py \
        --pred $PRED_SQL \
        --gold $GOLD_SQL \
        --db_path $DB/ \
        --table $TABLE \
        --mode pass_at_k \
        --save_pred_sqls False \
        --k 16 \
        --save_dir $SAVE_DIR >> ../../../../log/spider/origin/gptoss20b/${MODE}_spider-gptoss20b-pass@16.log 2>&1 < /dev/null &
done


