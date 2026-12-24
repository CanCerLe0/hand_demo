#!/bin/zsh
set -u
cd -- "${0:A:h}" || exit 1
python=.venv/bin/python
video=runs/day3/组会备用.mp4
weights=runs/day1/formal/weights/best.pt
expected=4abcf6c9cf48f57badb0a4a335c7c0828cc6277cc0d49ffb70052aaa4b1b6e79

check_release() {
    [[ -x "$python" ]] || { print -u2 "缺少本地 Python 环境，请参阅 README。"; return 1; }
    local digest
    digest=$(shasum -a 256 "$weights") || return 1
    [[ ${digest%% *} == "$expected" ]] || { print -u2 "正式权重校验失败。"; return 1; }
}

images() {
    check_release || return 1
    for sample in dorsum_coco/images/z0837.jpg palm_coco/images/z0751.jpg; do
        "$python" scripts/demo.py --source "data/source/$sample" --mirror || return 1
    done
}

replay() {
    print "切换至预录结果。若播放器未显示画面，可运行「./demo.command images」。"
    { [[ -s "$video" ]] && open -a 'QuickTime Player' "$video"; } || images
}

case ${1:-live} in
    live)
        print "实时摄像头：空格暂停，Q / Esc 退出。"
        if ! check_release || ! "$python" scripts/demo.py; then replay; fi ;;
    replay) replay ;;
    images) images ;;
    accept|rehearse)
        check_release || exit 1
        mkdir -p runs/day3 || exit 1
        input=()
        [[ $1 == rehearse ]] && input=(--source runs/对比视频.mov)
        log="runs/day3/${1}-$(date +%Y%m%d-%H%M%S)-$$.csv"
        print "五分钟验收，逐帧记录写入 $log"
        "$python" scripts/demo.py "${input[@]}" --acceptance-log "$log" ;;
    *) print -u2 "用法：./demo.command [live|replay|images|accept|rehearse]"; exit 2 ;;
esac
