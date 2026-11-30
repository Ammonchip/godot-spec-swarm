# InputMap e Construção Procedural de Nós (Godot 4.7+)

## Registrar Ações e Teclas no InputMap
O singleton global `InputMap` utiliza `add_action()` e `action_add_event()` (nunca `add_event` nem `add_event_to_action`), instanciando um `InputEventKey.new()` separado para cada tecla:

    if not InputMap.has_action("jump"):
        InputMap.add_action("jump")
        var ev_space := InputEventKey.new()
        ev_space.physical_keycode = KEY_SPACE
        InputMap.action_add_event("jump", ev_space)

## Criar Plataformas e Colisores via Código
Para gerar corpos físicos visíveis sem assets externos:

    var body := StaticBody2D.new()
    body.position = Vector2(400, 500)
    var col := CollisionShape2D.new()
    var shape := RectangleShape2D.new()
    shape.size = Vector2(800, 40)
    col.shape = shape
    body.add_child(col)

    var rect := ColorRect.new()
    rect.size = shape.size
    rect.position = -shape.size * 0.5
    rect.color = Color(0.3, 0.35, 0.4)
    body.add_child(rect)
    add_child(body)
