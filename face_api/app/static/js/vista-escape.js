/* Escaping for values interpolated into HTML built as strings.
 * Names, labels, camera ids etc. come from users, cameras and the State API. */
(function () {
    const MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '`': '&#96;' };

    // For element content and quoted attribute values.
    window.esc = function (value) {
        return String(value ?? '').replace(/[&<>"'`]/g, c => MAP[c]);
    };

    // For a quoted string argument inside an inline handler: onclick="f('${jsArg(x)}')".
    window.jsArg = function (value) {
        return String(value ?? '').replace(/[^A-Za-z0-9 _.\-]/g,
            c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
    };
})();
