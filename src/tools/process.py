# -*- coding: utf-8 -*-
# @Time    :   2026/03/29 08:34:56
# @Author  :   lixumin
# @FileName:   process.py


import base64
import re
import xml.etree.ElementTree as ET
import numpy as np
from svgpathtools import parse_path, Path, Line, CubicBezier, QuadraticBezier, Arc
from typing import List, Tuple
import io
from PIL import Image
# import cairosvg



class SVGCodeProcessConfig:
    def __init__(
        self,
        target_size: int = 512,
        sample_points: int = 100,
    ):
        self.target_size = target_size
        self.sample_points = sample_points

class SVGCodeProcess:
    def __init__(self, config: SVGCodeProcessConfig):
        self.config = config


    def _convert_color(self, color_str: str) -> str:
        """转换颜色为 token，例如 #FFFFFF -> <col_4095> (16*16*16)"""
        if not color_str or not color_str.startswith('#'):
            return color_str
        
        # 补全 #FFF 到 #FFFFFF
        if len(color_str) == 4:
            color_str = '#' + ''.join([c*2 for c in color_str[1:]])
            
        if len(color_str) == 7:
            try:
                r = int(color_str[1:3], 16) // 16
                g = int(color_str[3:5], 16) // 16
                b = int(color_str[5:7], 16) // 16
                # 将 16x16x16 的颜色空间映射到 0~4095
                col_idx = r * 256 + g * 16 + b
                return f"<col_{col_idx}>"
            except ValueError:
                pass
        return color_str

    def _convert_coordinates_to_tokens(self, svg_str: str) -> str:
        """将数字转换为坐标 token <loc_X>"""
        # 查找所有数字（包括负数和小数）并四舍五入到整数，转换为 <loc_X>
        # 但需要避免替换 id, 颜色, 标签名中的数字
        # 这里用正则简单替换不在标签名中的独立数字
        
        def replace_num(match):
            val = round(float(match.group(1)))
            # 限制在 0-512 范围内
            val = max(0, min(self.config.target_size, val))
            return f"<loc_{val}>"

        # 处理 path d 属性中的数字
        def replace_d_attr(match):
            d_content = match.group(1)
            # 匹配所有数字
            d_new = re.sub(r'(-?\d+(?:\.\d+)?)', replace_num, d_content)
            return f'd="{d_new}"'
            
        svg_str = re.sub(r'd="([^"]+)"', replace_d_attr, svg_str)
        
        # 处理其他可能包含坐标的属性，例如 x, y, width, height, cx, cy 等
        for attr in ['x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry', 'x1', 'y1', 'x2', 'y2']:
            def replace_attr(match):
                val = round(float(match.group(1)))
                val = max(0, min(self.config.target_size, val))
                return f'{attr}="<loc_{val}>"'
            svg_str = re.sub(fr'{attr}="(-?\d+(?:\.\d+)?)"', replace_attr, svg_str)
            
        return svg_str

    def _sample_path(self, path_d: str, num_points: int, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> str:
        """对路径进行采样，返回 M L 组成的折线路径，并应用坐标变换"""
        try:
            path = parse_path(path_d)
            if not path:
                return path_d
            
            # 采样 num_points 个点
            points = []
            for i in range(num_points):
                t = i / (num_points - 1)
                pt = path.point(t)
                x = round(pt.real * scale + tx)
                y = round(pt.imag * scale + ty)
                points.append((x, y))
            
            # 构建新的 d 属性
            new_d = [f"M {points[0][0]} {points[0][1]}"]
            for pt in points[1:]:
                new_d.append(f"L {pt[0]} {pt[1]}")
                
            if path.isclosed():
                new_d.append("Z")
                
            return " ".join(new_d)
        except Exception as e:
            return path_d

    def _flatten_path(self, path_d: str, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> str:
        """将贝塞尔曲线展平为线段 (只使用 M, L, Z)，并应用坐标变换"""
        try:
            path = parse_path(path_d)
            if not path:
                return path_d
            
            new_d = []
            for seg in path:
                if isinstance(seg, Line):
                    if not new_d:
                        start_x = round(seg.start.real * scale + tx)
                        start_y = round(seg.start.imag * scale + ty)
                        new_d.append(f"M {start_x} {start_y}")
                    end_x = round(seg.end.real * scale + tx)
                    end_y = round(seg.end.imag * scale + ty)
                    new_d.append(f"L {end_x} {end_y}")
                else:
                    # 对于贝塞尔曲线等，进行适度采样展平
                    num_samples = 10
                    if not new_d:
                        start_x = round(seg.start.real * scale + tx)
                        start_y = round(seg.start.imag * scale + ty)
                        new_d.append(f"M {start_x} {start_y}")
                    for i in range(1, num_samples + 1):
                        t = i / num_samples
                        pt = seg.point(t)
                        x = round(pt.real * scale + tx)
                        y = round(pt.imag * scale + ty)
                        new_d.append(f"L {x} {y}")
                        
            if path.isclosed():
                new_d.append("Z")
                
            return " ".join(new_d)
        except Exception:
            return path_d

    def _shape_to_path(self, elem: ET.Element):
        """将基本形状转换为 path"""
        tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
        
        if tag == 'rect':
            x = float(elem.attrib.get('x', 0))
            y = float(elem.attrib.get('y', 0))
            w = float(elem.attrib.get('width', 0))
            h = float(elem.attrib.get('height', 0))
            elem.attrib['d'] = f"M {x} {y} L {x+w} {y} L {x+w} {y+h} L {x} {y+h} Z"
            
        elif tag == 'circle':
            cx = float(elem.attrib.get('cx', 0))
            cy = float(elem.attrib.get('cy', 0))
            r = float(elem.attrib.get('r', 0))
            # 简单的圆弧近似或采样，这里用4段贝塞尔曲线或直接采样多边形
            elem.attrib['d'] = f"M {cx-r} {cy} A {r} {r} 0 1 0 {cx+r} {cy} A {r} {r} 0 1 0 {cx-r} {cy} Z"
            
        elif tag == 'ellipse':
            cx = float(elem.attrib.get('cx', 0))
            cy = float(elem.attrib.get('cy', 0))
            rx = float(elem.attrib.get('rx', 0))
            ry = float(elem.attrib.get('ry', 0))
            elem.attrib['d'] = f"M {cx-rx} {cy} A {rx} {ry} 0 1 0 {cx+rx} {cy} A {rx} {ry} 0 1 0 {cx-rx} {cy} Z"
            
        elif tag == 'line':
            x1 = float(elem.attrib.get('x1', 0))
            y1 = float(elem.attrib.get('y1', 0))
            x2 = float(elem.attrib.get('x2', 0))
            y2 = float(elem.attrib.get('y2', 0))
            elem.attrib['d'] = f"M {x1} {y1} L {x2} {y2}"
            
        elif tag in ['polyline', 'polygon']:
            points_str = elem.attrib.get('points', '').strip()
            if points_str:
                pts = re.split(r'[, ]+', points_str)
                d = []
                for i in range(0, len(pts)-1, 2):
                    cmd = "M" if i == 0 else "L"
                    d.append(f"{cmd} {pts[i]} {pts[i+1]}")
                if tag == 'polygon':
                    d.append("Z")
                elem.attrib['d'] = " ".join(d)
                
        # 移除原有的几何属性
        for attr in ['x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry', 'x1', 'y1', 'x2', 'y2', 'points']:
            if attr in elem.attrib:
                del elem.attrib[attr]
                
        # 更改标签名为 path
        elem.tag = 'path'

    def preprocess(self, svg_code: str) -> str:
        return svg_code

    def normalize(self, svg_code: str) -> str:
        """
        归一化svg代码
        :param svg_code: svg代码
        :return:
        """
        try:
            # 注册命名空间以避免 ns0 前缀
            ET.register_namespace('', "http://www.w3.org/2000/svg")
            
            # 处理可能的公式 latex <text class="latex">y=kx+b</text> 
            # ElementTree 解析会保留 text
            root = ET.fromstring(svg_code)
            
            # 解析原始 viewBox 和尺寸，计算缩放比例和偏移量
            orig_w, orig_h = float(self.config.target_size), float(self.config.target_size)
            min_x, min_y = 0.0, 0.0
            
            viewbox = root.attrib.get('viewBox')
            if viewbox:
                try:
                    vb_parts = list(map(float, viewbox.replace(',', ' ').split()))
                    if len(vb_parts) == 4:
                        min_x, min_y, orig_w, orig_h = vb_parts
                except ValueError:
                    pass
            else:
                w_str = root.attrib.get('width', str(self.config.target_size))
                h_str = root.attrib.get('height', str(self.config.target_size))
                w_match = re.search(r'([\d.]+)', w_str)
                h_match = re.search(r'([\d.]+)', h_str)
                if w_match and h_match:
                    orig_w = float(w_match.group(1))
                    orig_h = float(h_match.group(1))
            
            # 计算等比例缩放和居中偏移
            if orig_w > 0 and orig_h > 0:
                scale = min(self.config.target_size / orig_w, self.config.target_size / orig_h)
                tx = (self.config.target_size - orig_w * scale) / 2 - min_x * scale
                ty = (self.config.target_size - orig_h * scale) / 2 - min_y * scale
            else:
                scale, tx, ty = 1.0, 0.0, 0.0

            # 1. 固定 viewbox 512*512
            root.attrib['viewBox'] = f"0 0 {self.config.target_size} {self.config.target_size}"
            root.attrib['width'] = str(self.config.target_size)
            root.attrib['height'] = str(self.config.target_size)
            
            # 为了准确判断哪些元素在 marker 中，我们改用一种记录的方式
            marker_elements = set()
            for marker in root.iter():
                marker_tag = marker.tag.split('}')[-1] if '}' in marker.tag else marker.tag
                if marker_tag == 'marker':
                    for child in marker.iter():
                        marker_elements.add(child)

            for elem in root.iter():
                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                
                # marker 标签及其内部元素不做坐标转换和形状转换
                if elem in marker_elements or tag == 'marker':
                    continue
                    
                # 2. 去掉基础形状，都使用path来表示
                if tag in ['rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon']:
                    self._shape_to_path(elem)
                    tag = 'path'
                
                # 3. 函数采样100点拟合，通过 class="curve" 来定位
                # 4. 贝塞尔曲线使用Path + 坐标来替换 (只使用 M L Z)
                if tag == 'path' and 'd' in elem.attrib:
                    d = elem.attrib['d']
                    classes = elem.attrib.get('class', '').split()
                    
                    if 'curve' in classes:
                        elem.attrib['d'] = self._sample_path(d, self.config.sample_points, scale, tx, ty)
                    else:
                        elem.attrib['d'] = self._flatten_path(d, scale, tx, ty)
                        
                # 5. 颜色 token 转换
                # for attr in ['fill', 'stroke']:
                #     if attr in elem.attrib:
                #         elem.attrib[attr] = self._convert_color(elem.attrib[attr])
                        
                # 6. 对 <text> 标签的坐标和字号进行等比例缩放
                if tag == 'text':
                    if 'x' in elem.attrib:
                        try:
                            x_val = float(elem.attrib['x'])
                            elem.attrib['x'] = str(round(x_val * scale + tx))
                        except ValueError:
                            pass
                    if 'y' in elem.attrib:
                        try:
                            y_val = float(elem.attrib['y'])
                            elem.attrib['y'] = str(round(y_val * scale + ty))
                        except ValueError:
                            pass
                    
                    # 缩放 font-size
                    if 'font-size' in elem.attrib:
                        try:
                            # font-size 可能是 "12px" 或 "12"
                            fs_str = elem.attrib['font-size']
                            fs_match = re.search(r'([\d.]+)', fs_str)
                            if fs_match:
                                fs_val = float(fs_match.group(1))
                                new_fs = round(fs_val * scale)
                                # 保留原有的单位如果存在的话，或者简单替换数字部分
                                elem.attrib['font-size'] = re.sub(r'[\d.]+', str(new_fs), fs_str, count=1)
                        except Exception:
                            pass
                        
            # 生成 SVG 字符串
            normalized_svg = ET.tostring(root, encoding='unicode', method='xml')
            
            # 还原被转义的 < 和 >
            # normalized_svg = normalized_svg.replace('&lt;', '<').replace('&gt;', '>')
            
            # 6. 特殊token：坐标token 123 -> <loc_123>
            # normalized_svg = self._convert_coordinates_to_tokens(normalized_svg)

            
            return normalized_svg
            
        except Exception as e:
            print(f"Error normalizing SVG: {e}")
            return svg_code

    def __call__(self, svg_code: str) -> str:
        return self.normalize(self.preprocess(svg_code))

    def render_jpg(self, svg_code: str) -> bytes:
        """使用 cairosvg 渲染 SVG 为 JPG 字节流"""
        png_bytes = cairosvg.svg2png(bytestring=svg_code.encode("utf-8"), background_color="white")
        
        # 使用 Pillow 将 PNG 转换为 JPG
        image = Image.open(io.BytesIO(png_bytes))
        # 确保转换时处理透明通道，由于上面加了 background_color="white"，这步更加稳健
        if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
            # 创建一个白色背景的图像
            background = Image.new('RGB', image.size, (255, 255, 255))
            # 将可能带有透明通道的原图粘贴到白色背景上
            if image.mode == 'RGBA':
                background.paste(image, mask=image.split()[3]) # 3 is the alpha channel
            else: 
                background.paste(image.convert("RGBA"), mask=image.convert("RGBA").split()[3])
            image = background
        else:
            image = image.convert('RGB')
            
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=95)
        image_bytes = output.getvalue()

if __name__ == '__main__':
    svg_code = open('data/test_data/physics_005.svg', 'r', encoding='utf-8').read()
    process = SVGCodeProcess(SVGCodeProcessConfig())
    normalized_svg = process(svg_code)
    print(normalized_svg)
    with open('data/test_data/physics_005_normalized.svg', 'w', encoding='utf-8') as f:
        f.write(normalized_svg)
