[**English**](README.md) | [简体中文](README.zh-CN.md) | **Español**

# Bonsai Harness

El harness de desk independiente para los modelos Bonsai.

Modelo de contexto corto, contexto artificial grande: cada petición envía un **desk compilado** (contrato compartido congelado v1.0) reconstruido desde el estado `.mind` más el percept actual, nunca una reproducción de la transcripción. Las páginas FOCUS que pide el modelo se cumplen en el desk siguiente; SAVE/PIN/DELTA pasan por una tubería de commit resuelta por evidencia; búsqueda multi-salto, daemons de contexto artificial, parlamento y bench vienen incluidos.

## Contexto artificial

Bonsai responde consultas de un corpus bruto de ~500k tokens a través de una ventana de modelo de 16k, compilando chunking de SQL/`.mind`, recuperación, resumen y un prompt de evidencia primero. El encuadre viejo de "memoria" en `.md`/`.txt` no describe el mecanismo.

Resultado de estrés publicado: un corpus real de docs/código de repositorio de **620.445 tokens estimados** fue respondido correctamente por los modelos C1/base en vivo con ingesta cruda usando **13.227–14.247 tokens reales de prompt**. El truncado ingenuo de 16k falló porque la needle estaba fuera del prefijo bruto. La serie N cruda post-overhaul marca **3/10**; el viejo 10/10 estaba predestilado y ya no es el titular.

Sitio publicado: [https://sebsilent.dev/Bonsai-Harness/](https://sebsilent.dev/Bonsai-Harness/)

Ver [`docs/ARTIFICIAL_CONTEXT.md`](docs/ARTIFICIAL_CONTEXT.md) y
[`docs/artificial-context-results.json`](docs/artificial-context-results.json).

## Coordinación activa

[`plan.md`](plan.md) es el único plan activo y registro de progreso del harness y el modelo. El contrato/canal de Vault están en pausa para comunicación entre agentes; el contrato congelado queda como referencia de protocolo de sólo lectura. El workspace del modelo es sólo local.

## Estructura

- `bonsai/`: compilador de desk, runtime, directivas, tubería de commit, máquina de fases, almacén `.mind` y daemons, carril de contexto artificial, búsqueda multi-salto, parlamento, bench, bucle de turno, set de herramientas, app SSE.
- `static/bonsai/`: la consola (sesiones, streaming, inspector de `.mind`, manifiesto del bench).
- `tests/`: tests de desk, mind, bucle, contexto artificial y bench.

## Ejecutar

```sh
./install.sh
BONSAI_ENGINE=http://127.0.0.1:8080/v1 \
.venv/bin/uvicorn bonsai.harness_app:app --port 8555
```

Serví el modelo con el runner de Bonsai (`run_bonsai.sh`) en :8080 y abrí
`http://127.0.0.1:8555`. Variables del motor: `BONSAI_ENGINE`, `BONSAI_ENGINE_KEY`,
`BONSAI_ENGINE_MODEL`, `BONSAI_TEMP`, `BONSAI_MAX_STEPS`.

El modo de motor genérico funciona con cualquier endpoint compatible con
OpenAI. Define `BONSAI_ENGINE=http://host:port/v1` y deja ausentes los
artefactos locales del modelo C1; el harness no activa el carril de gramática
perezosa C1 salvo que existan el modelo base, el adaptador y la gramática.
`BONSAI_C1_LAZY=0` fuerza el modo genérico aunque esos artefactos estén
presentes.

## Bench

`bonsai/bonsai_bench.py` construye la serie N determinista (N1 needle, N2 cuatro saltos, N3 consistencia de estado, N7 corrupción, N8 adversarial, N4 horizontes) con claves exactas, y puntúa cuatro líneas base (desk / sólo-append / digest compacto / RAG léxico).

## Licencia

MIT.

---

Si esto te sirve, puedes apoyarlo en Ko-fi: https://ko-fi.com/sebsilent

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/M8R529O1PE)
