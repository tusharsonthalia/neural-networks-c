# common.mk — shared variables for all build targets
# Usage: include common.mk in Makefile.cpu / Makefile.cuda

INCLUDES   = -Iinclude
OBJ_DIR    = obj
TARGET     = neural_network

# Timer is shared across all backends (pure C, uses omp_get_wtime)
TIMER_OBJ  = $(OBJ_DIR)/timer.o

$(OBJ_DIR)/timer.o: src/timer.c include/timer.h
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f $(OBJ_DIR)/*.o $(TARGET)

.PHONY: clean
