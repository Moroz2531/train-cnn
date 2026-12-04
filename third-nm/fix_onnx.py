import onnx

def clean_conv_attributes(input_path, output_path):
    model = onnx.load(input_path)
    
    for node in model.graph.node:
        if node.op_type == 'Conv':
            # Удаляем auto_pad, если он есть
            for attr in list(node.attribute):
                if attr.name == 'auto_pad':
                    node.attribute.remove(attr)
                # Удаляем pads, если он равен [0,0,0,0]
                if attr.name == 'pads':
                    if list(attr.ints) == [0, 0, 0, 0]:
                        node.attribute.remove(attr)
    
    onnx.save(model, output_path)
    print(f"Атрибуты Conv очищены. Сохранено в {output_path}")

# Применяем к вашей минимальной модели
clean_conv_attributes("minimal_conv.onnx", "minimal_conv_clean.onnx")
