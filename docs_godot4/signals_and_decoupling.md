# Sinais e Desacoplamento em GDScript 4

## Sintaxe de Conexão e Emissão
No Godot 4, sinais são objetos de primeira classe (`Signal`):
- Conectar: `health_component.died.connect(_on_died)`
- Desconectar: `health_component.died.disconnect(_on_died)`
- Emitir com argumentos: `damaged.emit(amount, current_health)`
Nunca use a sintaxe antiga `connect("died", self, "_on_died")`.

## Duck Typing Seguro Entre Módulos
Para evitar dependências circulares ou erros de tipo quando scripts são validados isoladamente:
- Tipar referências externas como `Node`, `Area2D` ou `Resource`.
- Verificar capacidades antes de invocar:
```gdscript
if target != null and target.has_method("take_damage"):
    target.call("take_damage", damage)
```
