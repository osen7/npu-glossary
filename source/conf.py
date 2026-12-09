# Configuration file for the Sphinx documentation builder.

project = "昇腾 NPU 术语词典"
copyright = "2026, aosun"
author = "aosun"

extensions = ["myst_parser"]

# MyST：允许跨页标题锚点、定义列表和简单表格扩展。
myst_enable_extensions = ["colon_fence", "deflist", "fieldlist"]
myst_heading_anchors = 3

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

language = "zh_CN"

html_theme = "sphinx_rtd_theme"
html_title = "昇腾 NPU 术语词典"
html_static_path = ["_static"]
html_extra_path = ["_extra"]
html_css_files = ["custom.css"]
html_last_updated_fmt = "%Y-%m-%d"
html_theme_options = {
    "navigation_depth": 2,
    "collapse_navigation": True,
    "sticky_navigation": True,
}

# 华为文档站对自动抓取不友好；linkcheck 时按需忽略，构建本身不受影响。
linkcheck_ignore = [
    r"https://www\.hiascend\.com/.*",
    r"https://developer\.huawei\.com/.*",
]
