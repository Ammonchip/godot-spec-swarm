# Tweens e Timers no Godot 4

## Criação de Tweens Procedurais
No Godot 4, `Tween` não é mais um nó adicionado à árvore; ele é criado via `create_tween()`:
```gdscript
var tween: Tween = create_tween()
tween.set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
tween.tween_property(self, "modulate:a", 0.0, 0.25)
await tween.finished
```
Para animações paralelas no mesmo tween, encadeie `.set_parallel(true)` antes das chamadas `tween_property()`.

## Timers Assíncronos sem Nós Extras
Para intervalos curtos como cooldown de dash ou invencibilidade (i-frames):
```gdscript
await get_tree().create_timer(0.2).timeout
```
Nunca use `yield(..., "timeout")`, pois causa erro de parse no Godot 4.
