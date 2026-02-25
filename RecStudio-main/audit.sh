dataset="ml-100k"
model="BERT4Rec"

# audit the target model
python audit.py --dataset $dataset --target_model $model --shadow_model $model --train_seed 1 &
