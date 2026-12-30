package com.cocvision.demo

/** Absolute display pixels. Insets exclude unsafe touch points; they never shift the map. */
internal class PhoneMotion(val width: Int, val height: Int) {
    data class Area(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        fun contains(x: Float, y: Float) = x >= left && x < right && y >= top && y < bottom

        // Android interpolates between events. Both endpoints can be clear of a cutout.
        fun crosses(x: Float, y: Float, u: Float, v: Float): Boolean {
            if (maxOf(x, u) < left || minOf(x, u) >= right ||
                maxOf(y, v) < top || minOf(y, v) >= bottom) return false
            if (x == u || y == v) return true
            val a = (left - x) / (u - x)
            val b = (right - x) / (u - x)
            val c = (top - y) / (v - y)
            val d = (bottom - y) / (v - y)
            return maxOf(0f, minOf(a, b), minOf(c, d)) <= minOf(1f, maxOf(a, b), maxOf(c, d))
        }

        fun pixels() = "$left $top $right $bottom"
    }

    private var rotation: Int? = null
    private var blocked = emptyList<Area>()
    private var last: Pair<Float, Float>? = null

    fun frame(w: Int, h: Int, angle: Int, zones: List<Area>, capture: Pair<Int, Int>?): String? {
        if (w != width || h != height || angle < 0 || (rotation != null && angle != rotation))
            return "屏幕尺寸或方向变化，请保持横屏全屏，重新检测"
        if (capture != null && (capture.first != w || capture.second != h))
            return "共享范围与全屏不一致，请选择共享整个屏幕"
        rotation = angle
        blocked = zones.filter { it.left < it.right && it.top < it.bottom }
        return null
    }

    fun blockedAreas() = blocked.joinToString(";") { it.pixels() }

    fun path(points: List<Float>, start: Int, continuing: Boolean = false): String? {
        if (rotation == null) return "尚未核对手机画面"
        if (start < 0 || points.size - start < 2 || (points.size - start) % 2 != 0)
            return "手机拖动轨迹不完整"
        if (continuing && last != (points[start] to points[start + 1]))
            return "手机拖动接续点不一致"
        for (i in start until points.size step 2) {
            val x = points[i]
            val y = points[i + 1]
            if (!x.isFinite() || !y.isFinite() || x < 0 || y < 0 || x >= width || y >= height)
                return "手机拖动坐标超出屏幕"
            for (area in blocked) {
                if (area.contains(x, y) || i > start && area.crosses(points[i - 2], points[i - 1], x, y))
                    return "轨迹经过屏幕缺口或系统手势区（${area.pixels()}），请调整显示范围"
            }
        }
        return null
    }

    fun accepted(points: List<Float>?, more: Boolean) {
        last = if (more && points != null) points[points.size - 2] to points.last() else null
    }
}
