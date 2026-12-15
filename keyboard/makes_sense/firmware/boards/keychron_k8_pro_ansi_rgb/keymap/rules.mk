SRC += ms_qmk.c keyboard.c words.c guard.c secrets.c model.c ms_model_data.c ms_words_data.c ms_guard_data.c
MCU_LDSCRIPT = STM32L432xB
LTO_ENABLE = yes
ALLOW_WARNINGS = yes
RAW_ENABLE = yes
VIA_ENABLE = yes
KEYCHRON_RGB_ENABLE = no
