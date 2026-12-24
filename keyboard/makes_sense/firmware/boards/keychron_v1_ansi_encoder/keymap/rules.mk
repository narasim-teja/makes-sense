# The keyboard's jobs, the model engine, the glue, and the packed model, word list and guard build.py writes.
SRC += ms_qmk.c keyboard.c words.c guard.c secrets.c model.c ms_model_data.c ms_words_data.c ms_guard_data.c
# The STM32L432 on this board has 128 KB of flash; QMK's default link script assumes 256 KB, so a build that is
# too large would link without complaint.
MCU_LDSCRIPT = STM32L432xB
LTO_ENABLE = yes
