# Representation files:
['subject_id', 'q', 'modality', 'rep', 'label', 'split', 'rep_idx'] \
q in [1-13] \
subject_id example G0S4S9P6_0849 

# unmatched
final_table_for_matching_splitted_13_7_26_pre_training.parquet
Column: grid_pattern, Example value: 1111111111100, Unique values: 3104, Null values: 0
Column: avail_pattern, Example value: 1111111111100, Unique values: 2053, Null values: 0
Column: unique_id, Example value: B5K5R6F2, Unique values: 87036, Null values: 0
Column: split, Example value: train, Unique values: 3, Null values: 0
Column: rempli_seulq11, Example value: 0, Unique values: 3, Null values: 0
Column: rempli_seulq12, Example value: 0.0, Unique values: 2, Null values: 33482
Column: case_grid_pattern, Example value: 1111111111100, Unique values: 3104, Null values: 0

# matched data
Column: unique_id
Column: split
Column: case_control
Column: last_avail_q
Column: rempli_pattern
Column: case_pattern
Column: grid_pattern
Column: case_grid_pattern
Column: diag_park_final1_quest
Column: at_least_warning
Column: case_dt_dateq1
Column: case_dt_dateq2
Column: case_dt_dateq3
Column: case_dt_dateq4
Column: case_dt_dateq5
Column: case_dt_dateq6
Column: case_dt_dateq7
Column: case_dt_dateq8
Column: case_dt_dateq9
Column: case_dt_dateq10
Column: case_dt_dateq11
Column: case_dt_dateq12
Column: case_dt_dateq13
Column: q_1_num_X
Column: q_2_num_X
Column: q_3_num_X
Column: q_4_num_X
Column: q_5_num_X
Column: q_6_num_X
Column: q_7_num_X
Column: q_8_num_X
Column: q_9_num_X
Column: q_10_num_X
Column: q_11_num_X
Column: q_12_num_X
Column: q_13_num_X
Column: q_1_num_text
Column: q_2_num_text
Column: q_3_num_text
Column: q_4_num_text
Column: q_5_num_text
Column: q_6_num_text
Column: q_7_num_text
Column: q_8_num_text
Column: q_9_num_text
Column: q_10_num_text
Column: q_11_num_text
Column: q_12_num_text
Column: q_13_num_text
Column: q_1_num_digit
Column: q_2_num_digit
Column: q_3_num_digit
Column: q_4_num_digit
Column: q_5_num_digit
Column: q_6_num_digit
Column: q_7_num_digit
Column: q_8_num_digit
Column: q_9_num_digit
Column: q_10_num_digit
Column: q_11_num_digit
Column: q_12_num_digit
Column: q_13_num_digit
Column: etudegp
Column: profq2
Column: lateralite
Column: relative_age
Column: birth_date
Column: follow_up_time
Column: rempli_seulq12
Dataframe head:
       unique_id  split  case_control  last_avail_q rempli_pattern  \
0  A6K2W8Y9_0001  train             1             9  1111111111000   
1  A8I0J0Q5_0001  train             0             9  1111111111110   
2  M3B7N4R2_0001  train             0             9  1111111111100   
3  C6B7M5Z8_0001  train             0             9  1111111111000   
4  A2U0T8E9_0001  train             0             9  1111111111100   

    case_pattern   grid_pattern case_grid_pattern  diag_park_final1_quest  \
0  1111111111000  0100111111000     0100111111000                       1   
1  1111111111000  1110111111110     0100111111000                       0   
2  1111111111000  1111111111100     0100111111000                       0   
3  1111111111000  0111111111000     0100111111000                       0   
4  1111111111000  1111111111100     0100111111000                       0   

   at_least_warning  case_dt_dateq1  case_dt_dateq2  case_dt_dateq3  \
0                 0      -19.958932      -17.456537      -15.958932   
1                 0      -19.958932      -17.456537      -15.958932   
2                 0      -19.958932      -17.456537      -15.958932   
3                 0      -19.958932      -17.456537      -15.958932   
4                 0      -19.958932      -17.456537      -15.958932   

   case_dt_dateq4  case_dt_dateq5  case_dt_dateq6  case_dt_dateq7  \
0      -14.455852      -12.210815       -8.941821       -6.554415   
1      -14.455852      -12.210815       -8.941821       -6.554415   
2      -14.455852      -12.210815       -8.941821       -6.554415   
3      -14.455852      -12.210815       -8.941821       -6.554415   
4      -14.455852      -12.210815       -8.941821       -6.554415   

   case_dt_dateq8  case_dt_dateq9  case_dt_dateq10  case_dt_dateq11  \
0       -3.950719       -0.908966         2.505133              NaN   
1       -3.950719       -0.908966         2.505133              NaN   
2       -3.950719       -0.908966         2.505133              NaN   
3       -3.950719       -0.908966         2.505133              NaN   
4       -3.950719       -0.908966         2.505133              NaN   

   case_dt_dateq12  case_dt_dateq13  q_1_num_X  q_2_num_X  q_3_num_X  \
0              NaN              NaN       -1.0       75.0       -1.0   
1              NaN              NaN       85.0       73.0       26.0   
2              NaN              NaN      120.0       76.0       25.0   
3              NaN              NaN       -1.0       96.0       26.0   
4              NaN              NaN       85.0       83.0       23.0   

   q_4_num_X  q_5_num_X  q_6_num_X  q_7_num_X  q_8_num_X  q_9_num_X  \
0       -1.0       23.0       23.0       32.0       45.0       16.0   
1       -1.0       23.0        6.0       17.0      469.0        4.0   
2       29.0       29.0       27.0       32.0      455.0       16.0   
3       19.0       16.0       17.0       22.0      344.0       17.0   
4       26.0       24.0       18.0       26.0      465.0       26.0   

   q_10_num_X  q_11_num_X  q_12_num_X  q_13_num_X  q_1_num_text  q_2_num_text  \
0        63.0        -1.0        -1.0        -1.0          -1.0          38.0   
1        73.0        71.0       128.0        -1.0          20.0           0.0   
2       101.0        89.0        -1.0        -1.0          10.0          18.0   
3        65.0        -1.0        -1.0        -1.0          -1.0          37.0   
4        84.0        54.0        -1.0        -1.0          20.0          18.0   

   q_3_num_text  q_4_num_text  q_5_num_text  q_6_num_text  q_7_num_text  \
0          -1.0          -1.0          38.0          17.0          34.0   
1           0.0          -1.0           0.0           0.0           0.0   
2          14.0          24.0          65.0          59.0          45.0   
3           4.0          10.0          19.0          31.0          20.0   
4          25.0          78.0          34.0          40.0           9.0   

   q_8_num_text  q_9_num_text  q_10_num_text  q_11_num_text  q_12_num_text  \
0          62.0           0.0            1.0           -1.0           -1.0   
1          14.0           0.0            3.0            5.0            2.0   
2          89.0          41.0           96.0          160.0           -1.0   
3          39.0          26.0            0.0           -1.0           -1.0   
4          73.0          44.0           33.0           13.0           -1.0   

   q_13_num_text  q_1_num_digit  q_2_num_digit  q_3_num_digit  q_4_num_digit  \
0           -1.0           -1.0           22.0           -1.0           -1.0   
1           -1.0           25.0           11.0            6.0           -1.0   
2           -1.0           21.0           42.0           22.0           73.0   
3           -1.0           -1.0           23.0           17.0           40.0   
4           -1.0           21.0           20.0           16.0           49.0   

   q_5_num_digit  q_6_num_digit  q_7_num_digit  q_8_num_digit  q_9_num_digit  \
0           17.0           36.0           30.0           59.0           26.0   
1           17.0           23.0           24.0           73.0           19.0   
2           41.0           38.0           72.0          109.0          116.0   
3           25.0           30.0           52.0          169.0           56.0   
4           26.0           39.0           52.0           87.0           47.0   

   q_10_num_digit  q_11_num_digit  q_12_num_digit  q_13_num_digit  etudegp  \
0            10.0            -1.0            -1.0            -1.0        1   
1            35.0            33.0            24.0            -1.0        1   
2           120.0            78.0            -1.0            -1.0        1   
3             9.0            -1.0            -1.0            -1.0        1   
4            94.0            34.0            -1.0            -1.0        1   

   profq2  lateralite  relative_age  birth_date  follow_up_time  \
0       0           0             4  1928-04-01       19.958932   
1       0           0             5  1928-11-01       28.542094   
2       0           0             5  1929-08-01       28.043806   
3       0           0             5  1929-07-01       21.418207   
4       0           0             4  1928-06-01       28.459959   

   rempli_seulq12  
0             NaN  
1             1.0  
2             NaN  
3             NaN  
4             NaN  

# age_at_q
derived from final_table_for_matching_splitted_13_7_26.csv -> has both the pre-train and train ids
age_q{i} with the age at questionnaire i (1-13)
ident_project (id of the person)
birth_date

# case_dt file
Column: unique_id
Column: case_control
Column: diag_park_final1_quest
Column: group
Column: ident_projet
Column: case_id
Column: age_at_d
Column: case_dt_dateq1
Column: case_dt_dateq2
Column: case_dt_dateq3
Column: case_dt_dateq4
Column: case_dt_dateq5
Column: case_dt_dateq6
Column: case_dt_dateq7
Column: case_dt_dateq8
Column: case_dt_dateq9
Column: case_dt_dateq10
Column: case_dt_dateq11
Column: case_dt_dateq12
Column: case_dt_dateq13
Column: age_at_date_suivi_diagnosis
Dataframe head:
       unique_id  case_control  diag_park_final1_quest group ident_projet  \
0  A6K2W8Y9_0001             1                       1  0001     A6K2W8Y9   
1  A8I0J0Q5_0001             0                       0  0001     A8I0J0Q5   
2  M3B7N4R2_0001             0                       0  0001     M3B7N4R2   
3  C6B7M5Z8_0001             0                       0  0001     C6B7M5Z8   
4  A2U0T8E9_0001             0                       0  0001     A2U0T8E9   

    case_id   age_at_d  case_dt_dateq1  case_dt_dateq2  case_dt_dateq3  \
0  A6K2W8Y9  81.245722      -19.958932      -17.456537      -15.958932   
1  A6K2W8Y9  81.245722      -19.627652      -17.957563      -16.544832   
2  A6K2W8Y9  81.245722      -20.375086      -18.789870      -17.292266   
3  A6K2W8Y9  81.245722      -20.208077      -18.704997      -17.207392   
4  A6K2W8Y9  81.245722      -19.126626      -17.538672      -15.622177   

   case_dt_dateq4  case_dt_dateq5  case_dt_dateq6  case_dt_dateq7  \
0      -14.455852      -12.210815       -8.941821       -6.554415   
1      -15.041752      -12.785763       -9.544148       -7.540041   
2      -15.789185      -13.459274      -10.286105       -8.298426   
3      -15.704312      -13.453799      -10.198494       -8.205339   
4      -14.622861      -11.685147       -8.837782       -6.945927   

   case_dt_dateq8  case_dt_dateq9  case_dt_dateq10  case_dt_dateq11  \
0       -3.950719       -0.908966         2.505133              NaN   
1       -4.517454       -1.574264         1.935661         4.867899   
2       -5.240246       -2.346338         1.130732         4.145106   
3       -5.207392       -2.247775         1.210130              NaN   
4       -3.972621       -1.054073         2.368241         5.327858   

   case_dt_dateq12  case_dt_dateq13  age_at_date_suivi_diagnosis  
0              NaN              NaN                    81.245722  
1         8.391513              NaN                    90.160164  
2              NaN              NaN                    88.914442  
3              NaN              NaN                    82.455852  
4              NaN              NaN                    90.579055 

# questionnaire patterns from shards
e.g. /home/a_morelli/datasets/id_lists/pattern_dfs/pattern_df_20261204_115429.csv
Column: unique_id -> G0S4S9P6_0849 \
Column: ext 
Column: shard
Column: offset
Column: size
Column: q
Column: modality
Column: avail
Column: rempli_avail
Column: grid_avail
Column: decode_error
Column: decode_msg

Dataframe head:
       unique_id                         ext                           shard  \
0  B6X4P6Z1_0690                    q1.X.png  test/worker15_shard-000000.tar   
1  B6X4P6Z1_0690                 q1.hand.png  test/worker15_shard-000000.tar   
2  B6X4P6Z1_0690  q1.hand_sentences_full.png  test/worker15_shard-000000.tar   
3  B6X4P6Z1_0690               q1.number.png  test/worker15_shard-000000.tar   
4  B6X4P6Z1_0690        q1.number_random.png  test/worker15_shard-000000.tar   

   offset   size  q             modality  avail  rempli_avail  grid_avail  \
0    4608  11050  1                    X   True          True        True   
1   17408    342  1                 hand  False          True        True   
2   19456    342  1  hand_sentences_full  False          True        True   
3   21504   5221  1               number   True          True        True   
4   28672   5286  1        number_random   True          True        True   

   decode_error  decode_msg  
0         False         NaN  
1         False         NaN  
2         False         NaN  
3         False         NaN  
4         False         NaN  


# Features extracted ("/home/a_morelli/models/model_training_logs/PD/feature_extraction/17092026/statistics_PD.csv")
has columns : split and subject_id, all other columns are  in the form q1_text_original_is_uniform 

# Features extracted ("/home/a_morelli/models/model_training_logs/PD/feature_extraction/17092026/statistics_PD.csv")
has columns : unique_id, mod, q, split, others, features