# The keyboard's jobs, the model engine, the glue, and the packed model, word list and guard build.py writes.
SRC += ms_qmk.c keyboard.c words.c guard.c secrets.c model.c ms_model_data.c ms_words_data.c ms_guard_data.c
LTO_ENABLE = yes
