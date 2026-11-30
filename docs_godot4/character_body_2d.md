# CharacterBody2D (Godot 4.7+)

## Movimento e Colisão com move_and_slide
No Godot 4, `CharacterBody2D.move_and_slide()` não recebe argumentos. Ele utiliza diretamente as propriedades nativas `velocity` (Vector2) e `up_direction` (padrão `Vector2.UP`).
- Nunca redeclare `var velocity` no script; utilize a propriedade herdada.
- Para plataformas e rampas, configure `floor_snap_length = 8.0` e `floor_max_angle = deg_to_rad(45.0)` em `_ready()`.
- Use `is_on_floor()`, `is_on_wall()` e `get_wall_normal()` somente após chamar `move_and_slide()`.

## Coyote Time e Jump Buffer
Para controles responsivos em jogos 2D, evite `yield` (removido no Godot 4). Utilize contadores de tempo decrementados em `_physics_process(delta: float)` ou `SceneTreeTimer`:
- `coyote_timer = maxf(0.0, coyote_timer - delta)`
- `jump_buffer_timer = maxf(0.0, jump_buffer_timer - delta)`
