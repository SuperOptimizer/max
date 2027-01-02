# make: layers, on a Mac (brew install molten-vk vulkan-headers) or, without a window, on Linux (libcurl, Vulkan's headers). On Windows: win.sh
CFLAGS ?= -O3 -march=native
SRC = main.c ui.c gpu.c stream.c surf.c jpeg.c png.c posix.c third_party/sfc/src/surfcomp.c
ALL = -std=gnu2x -Wall -Wextra -D_GNU_SOURCE -Ithird_party/sfc $(CFLAGS)
ifeq ($(shell uname -s),Darwin)
BREW := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
ALL += -I$(BREW)/include -Wno-deprecated-declarations
SRC += mac.m
LIBS = -framework Cocoa -framework QuartzCore -lcurl
ALL += -fobjc-arc
else
SRC += none.c
LIBS = -lcurl -lm -lpthread -ldl
endif
layers: $(SRC) app.h font.h spv.h third_party/volcomp.h Makefile
	$(CC) $(ALL) -o $@ $(SRC) $(LIBS)
clean:
	rm -f layers
.PHONY: clean
