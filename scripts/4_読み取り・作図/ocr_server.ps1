# ocr_windows.ps1 と同じ読み取りを、起動したまま何枚も続けて行う（1 枚ごとの起動に約 1 秒かかるため）。
# 標準入力から「画像のパス<TAB>出力 JSON のパス」を 1 行ずつ受け取り、読み終えるたびに "done" を 1 行返す。
# 空行または入力の終わりで止まる。中身の読み方は ocr_windows.ps1 と同じ。
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
[Console]::InputEncoding = New-Object Text.UTF8Encoding $false
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) {
    $t = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    $t.Result
}

while ($true) {
    $req = [Console]::In.ReadLine()
    if ([string]::IsNullOrEmpty($req)) { break }
    $ImagePath, $OutJson = $req -split "`t", 2
    try {
        $full = (Resolve-Path -LiteralPath $ImagePath).Path
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($full)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('ja'))
        $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $stream.Dispose()

        $lines = @()
        foreach ($ln in $result.Lines) {
            $words = @()
            foreach ($w in $ln.Words) {
                $r = $w.BoundingRect
                $words += @{ text = $w.Text; x = $r.X; y = $r.Y; w = $r.Width; h = $r.Height }
            }
            $lines += @{ text = $ln.Text; words = $words }
        }
        $json = ConvertTo-Json -InputObject @{ lines = $lines } -Depth 6
        [IO.File]::WriteAllText($OutJson, $json, (New-Object Text.UTF8Encoding $false))
        [Console]::Out.WriteLine("done")
    } catch {
        [Console]::Out.WriteLine("error")
    }
    [Console]::Out.Flush()
}
