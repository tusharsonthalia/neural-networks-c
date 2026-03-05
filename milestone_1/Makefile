CC = gcc-15
CFLAGS = -Iinclude -Wall -Wextra -O3 -march=native -ffast-math -flto -fopenmp
# CFLAGS = -Iinclude -Wall -Wextra -O3 -march=native -ffast-math -fopt-info-vec-optimized -flto -fopenmp
# CFLAGS = -Iinclude -Wall -Wextra -O3 -march=native -ffast-math -fopt-info-vec-optimized -fopt-info-vec-missed -flto -fopenmp
LDFLAGS = -lm -fopenmp

OBJ = obj/neural_network.o obj/timer.o
TARGET = neural_network

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(OBJ) -o $@ $(LDFLAGS)

obj/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(TARGET)

.PHONY: all clean

run: 
	make && ./neural_network && make clean

make run_time:
	make && time ./neural_network