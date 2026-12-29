@echo off
rem Builds "dist\TextureBridge.exe" (needs: pip install -r requirements.txt pyinstaller)
rem Without a C compiler the program still works, only slower
set LIBRARY=
python "%~dp0build_strokes.py" && set LIBRARY=--add-binary "%~dp0strokes.dll;."
python -m PyInstaller --noconfirm --clean --onefile --windowed --name "TextureBridge" --icon "%~dp0app.ico" --add-data "%~dp0ui.html;." --add-data "%~dp0logo.svg;." --add-data "%~dp0app.ico;." --add-data "%~dp0lang;lang" --add-data "%~dp0strokes.hlsl;." %LIBRARY% --hidden-import imagecodecs._png --hidden-import imagecodecs._jpeg2k --hidden-import imagecodecs._jpeg --hidden-import imagecodecs._lz4 --hidden-import imagecodecs._shared --hidden-import imagecodecs._shared_cython --distpath "%~dp0dist" --workpath "%TEMP%\texturebridge_build" --specpath "%TEMP%\texturebridge_build" "%~dp0app.py"
