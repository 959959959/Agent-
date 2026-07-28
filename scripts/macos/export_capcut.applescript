on run argv
    set appPath to item 1 of argv
    set projectPath to item 2 of argv
    set outputPath to item 3 of argv

    do shell script "open -a " & quoted form of appPath
    delay 4

    tell application "System Events"
        if UI elements enabled is false then error "请在系统设置 > 隐私与安全性 > 辅助功能中授权本客户端"
        set appName to name of application file appPath
        tell process appName
            set frontmost to true
            -- 目标 Mac 首次安装后需用当前 CapCut 版本校准按钮名称。
            keystroke "o" using {command down}
            delay 1
            keystroke projectPath
            key code 36
            delay 5
            keystroke "e" using {command down}
            delay 3
            keystroke outputPath
            key code 36
        end tell
    end tell

    repeat 450 times
        try
            do shell script "test -s " & quoted form of outputPath
            return "ok"
        on error
            delay 2
        end try
    end repeat
    error "等待导出文件超时"
end run
