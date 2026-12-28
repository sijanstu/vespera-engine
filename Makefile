BLOOD ?= blood
RETINA_PORT ?= 5181

.PHONY: check test lint world serve run-studio all

all: check test lint world

check:
	$(BLOOD) check

test:
	$(BLOOD) test

lint:
	$(BLOOD) lint

# Rebuild the WebAssembly world generator consumed by retina/.
world:
	$(BLOOD) build bridge --target wasm32-unknown-unknown --emit cdylib -o retina/world.wasm

serve: world
	@echo "VESPERA Realms: http://localhost:$(RETINA_PORT)/index.html"
	@cd retina && python3 -m http.server $(RETINA_PORT)

run-studio:
	$(BLOOD) run studio.main
