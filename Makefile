# Wrappers over docker compose and scripts/model.sh.
ROUTER_PORT ?= 8100
ROUTER_URL ?= http://localhost:$(ROUTER_PORT)

# Service-owned targets live with what they serve; included, not duplicated.
include ollama/ollama.mk

# Every compose file; only the "all" targets name them.
COMPOSE_ALL := docker compose -f compose.yml -f compose.rerankers.yml -f laya/compose.laya.yml -f agentjev/compose.agentjev.yml -f ollama/compose.ollama.yml -f jina/compose.jina.yml -f jina-embed/compose.jina-embed.yml -f omnijev/compose.omnijev.yml -f julia/compose.julia.yml -f voice/compose.voice.yml -f chatterbox/compose.chatterbox.yml -f vieneu/compose.vieneu.yml -f compose.qwen-embed.yml

# Concurrency is instances per Python profile, not workers: CONCURRENCY=2 adds
# the profile's second replica (-b) on the other card, with its own port; the
# router alternates requests between the two, exactly like the default stack's
# -b services. Default 1 keeps a single instance.
CONCURRENCY ?= 1

# GPU= moves a profile's first replica to another card: make up-laya GPU=1.
# Empty means the compose default (first replica GPU 0). The second replica
# takes the other card unless GPU_B is set explicitly.
GPU ?= $(GPU_EXTRAS)
GPU_B ?= $(if $(filter 0,$(GPU)),1,$(if $(filter 1,$(GPU)),0,1))

# --profile for a Python service, adding its -b replica when CONCURRENCY=2.
py-profiles = --profile $(1)$(if $(filter 2,$(CONCURRENCY)), --profile $(1)-b)

.DEFAULT_GOAL := help

# `make` alone prints this. Every target carries its own `## ` line (including
# ollama/ollama.mk), so the target list has one source; the flags block is
# hand-kept because make cannot introspect variables.
help: ## list every target and flag
	@printf 'Targets:\n'
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-22s %s\n", $$1, $$2}'
	@printf '\nFlags (make <target> VAR=value):\n'
	@printf '  %-22s %s\n' \
		'GPU=<card>'      'first replica card (default 0); also the ad-hoc slot card' \
		'GPU_B=<card>'    'second replica card (default: the other card)' \
		'CONCURRENCY=1|2' 'replicas per Python profile (default 1)' \
		'ROUTER_PORT=<p>' 'router port for `make models` (default 8100)' \
		'ROUTER_URL=<url>' 'router base for `make smoke` (default http://localhost:$(ROUTER_PORT))' \
		'SVC=<service>'   'service for `make logs`' \
		'MODEL=<id>'      'model for `make run` (ad-hoc TEI slot)' \
		'NAME=<name>'     'slot name for `make run` / `make stop`' \
		'PORT=<p>'        'host port for `make run`'
	@printf '\nCompose variables are catalogued in .env.example.\n'

up: ## build (router) and start the default stack
	docker compose up -d --build

up-all: ## the default stack plus every profile
	$(COMPOSE_ALL) --profile "*" up -d --build

down: ## stop and remove the default-profile stack
	docker compose down

# Loads every profile file, so it removes the router too — nothing survives.
down-all: ## stop and remove EVERY profile, plus every ad-hoc slot
	$(COMPOSE_ALL) --profile "*" down --remove-orphans
	@ids="$$(docker ps -aq --filter label=tei.backend=1)"; \
	if [ -n "$$ids" ]; then docker rm -f $$ids; else echo "no ad-hoc slots"; fi

up-rerankers: ## start the default stack plus the four bake-off rerankers (GPU 0)
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f compose.rerankers.yml --profile rerankers up -d

down-rerankers: ## stop and remove the bake-off rerankers only
	docker compose -f compose.rerankers.yml --profile rerankers down

up-qwen-embed: ## start the default stack plus the Qwen3 embedder pair
	docker compose -f compose.yml -f compose.qwen-embed.yml --profile qwen-embed up -d

down-qwen-embed: ## stop and remove the Qwen3 embedder pair only
	docker compose -f compose.qwen-embed.yml --profile qwen-embed down

# One profile's up/down pair; every Python profile shares the shape, so the
# six pairs call these instead of repeating the compose flags. Build only the
# profile's own service(s) so `up` never rebuilds/recreates the router.
define build-py
docker compose -f compose.yml -f $(1)/compose.$(1).yml $(call py-profiles,$(1)) build $(1)$(if $(filter 2,$(CONCURRENCY)), $(1)-b)
endef
define up-py
$(call build-py,$(1))
GPU_EXTRAS=$(GPU) GPU_EXTRAS_B=$(GPU_B) docker compose -f compose.yml -f $(1)/compose.$(1).yml $(call py-profiles,$(1)) up -d
endef
define down-py
docker compose -f $(1)/compose.$(1).yml --profile $(1) --profile $(1)-b down
endef

up-laya: ## start the default stack plus the Laya service (CONCURRENCY=2: second replica)
	$(call up-py,laya)

down-laya: ## stop and remove the Laya service, both replicas
	$(call down-py,laya)

up-agentjev: ## start the default stack plus the AgentJev service (CONCURRENCY=2: second replica)
	$(call up-py,agentjev)

down-agentjev: ## stop and remove the AgentJev service, both replicas
	$(call down-py,agentjev)

up-jina: ## start the default stack plus the Jina reranker (CONCURRENCY=2: second replica, non-commercial)
	$(call up-py,jina)

down-jina: ## stop and remove the Jina service, both replicas
	$(call down-py,jina)

up-jina-embed: ## start the default stack plus the Jina embedder (CONCURRENCY=2: second replica, non-commercial)
	$(call up-py,jina-embed)

down-jina-embed: ## stop and remove the Jina embedder, both replicas
	$(call down-py,jina-embed)

up-omnijev: ## start the default stack plus the OmniJev service (CONCURRENCY=2: second replica, Apache-2.0)
	$(call up-py,omnijev)

down-omnijev: ## stop and remove the OmniJev service, both replicas
	$(call down-py,omnijev)

up-julia: ## start the default stack plus the Julia-1 service (CONCURRENCY=2: second replica, Apache-2.0)
	$(call up-py,julia)

down-julia: ## stop and remove the Julia-1 service, both replicas
	$(call down-py,julia)

up-voice: ## start the default stack plus the VoxCPM2 voice service (vLLM-Omni, one GPU)
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f voice/compose.voice.yml --profile voice build voice
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f voice/compose.voice.yml --profile voice up -d

down-voice: ## stop and remove the voice service
	docker compose -f voice/compose.voice.yml --profile voice down

up-chatterbox: ## start the default stack plus the Chatterbox service (English, vLLM-Omni, one GPU)
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f chatterbox/compose.chatterbox.yml --profile chatterbox build chatterbox
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f chatterbox/compose.chatterbox.yml --profile chatterbox up -d

down-chatterbox: ## stop and remove the chatterbox service
	docker compose -f chatterbox/compose.chatterbox.yml --profile chatterbox down

up-vieneu: ## start the default stack plus the VieNeu service (Vietnamese, one GPU)
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f vieneu/compose.vieneu.yml --profile vieneu build vieneu
	GPU_EXTRAS=$(GPU) docker compose -f compose.yml -f vieneu/compose.vieneu.yml --profile vieneu up -d

down-vieneu: ## stop and remove the vieneu service
	docker compose -f vieneu/compose.vieneu.yml --profile vieneu down

status: ## live model of each server
	scripts/model.sh status

models: ## the router's union of models
	curl -s localhost:$(ROUTER_PORT)/v1/models

health: ## per-server /health (curl, not wget: the TEI image has no wget)
	@printf 'reranker  '; docker compose exec -T reranker curl -fsS http://127.0.0.1:80/health 2>/dev/null || printf 'down'; echo
	@printf 'voyage-embed '; docker compose exec -T voyage-embed python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:80/health')" >/dev/null 2>&1 && echo ok || echo down

logs: ## follow one service: make logs SVC=reranker
	docker compose logs -f $(SVC)

throughput: ## vLLM's tokens/s and queue depth while it works
	@out="$$(docker compose logs --since 5m voyage-embed voyage-embed-b 2>/dev/null | grep -E 'Avg prompt throughput|Running:' | tail -20)"; \
	if [ -n "$$out" ]; then echo "$$out"; else echo "no throughput lines yet - vLLM writes them per interval while it works"; fi

smoke: ## live smoke through the router (one inference per model kind)
	ROUTER_URL="$(ROUTER_URL)" node scripts/smoke.mjs

test: ## the unit tests (no GPU, no servers)
	node --test router/backends.test.mjs router/dispatch.test.mjs scripts/smoke-config.test.mjs scripts/compose-files.test.mjs eval/rank.test.mjs eval/compare.test.mjs
	uv run --no-project --with fastapi python py-common/stack_service_test.py
	uv run --no-project --with fastapi --with httpx python py-common/services_test.py

eval-golden: ## reranker bake-off over the golden subset (fast regression, not a serving decision)
	ROUTER_URL="$(ROUTER_URL)" node eval/run.mjs

run: ## start a free ad-hoc TEI slot: make run MODEL=... [NAME=] [GPU=] [PORT=]
	scripts/run.sh "$(MODEL)" $(if $(NAME),--name $(NAME)) $(if $(GPU),--gpu $(GPU)) $(if $(PORT),--port $(PORT))

stop: ## remove an ad-hoc slot: make stop NAME=tei-...
	scripts/stop.sh "$(NAME)"
