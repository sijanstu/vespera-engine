BLOOD ?= blood
RETINA_PORT ?= 5181
# Local Apple-silicon box: use every logical core for independent checks, tests and texture jobs.
JOBS ?= $(shell sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

.PHONY: check test lint world serve desktop run-studio all dev-check textures models site

all: check test lint world

dev-check:
	@# Blood's incremental build cache is owned per process: build first, then run read-only test + lint in parallel.
	@$(MAKE) check
	@$(MAKE) world
	@( $(MAKE) test & p1=$$!; $(MAKE) lint & p2=$$!; wait $$p1 && wait $$p2 )

# Rebuild the CC0 Poly Haven pack in parallel. Point PH_SRC at a folder of 1K source JPGs.
textures:
	JOBS=$(JOBS) python3 scripts/pack-textures.py --src "$(PH_SRC)" --jobs $(JOBS)

# Rebuild the optional CC0 character pack from extracted Quaternius Standard packs.
models:
	python3 scripts/build_character_pack.py --packs "$(QUAT_SRC)" --out retina/models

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

# Full-performance desktop window (Chrome/Brave app mode, uncapped frame rate).
desktop: world
	@(cd retina && python3 -m http.server $(RETINA_PORT) >/dev/null 2>&1 &) ; sleep 1
	@sh scripts/desktop.sh "http://localhost:$(RETINA_PORT)/index.html"

run-studio:
	$(BLOOD) run studio.main

# Build the landing page with Blood itself (site/app, via pinned anomalyco/blood-web).
site:
	BLOOD_BIN="$(BLOOD)" sh site/build.sh
