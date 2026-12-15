const drafts = new WeakMap();
const svgNamespace = "http://www.w3.org/2000/svg";

export default function ({ parentElement, data, setStateValue }) {
    const svg = parentElement.querySelector("#image");
    const photo = parentElement.querySelector("#photo");
    const guide = parentElement.querySelector("#guide");
    const markers = parentElement.querySelector("#vertices");
    const cursor = parentElement.querySelector("#cursor");
    const finish = parentElement.querySelector("#finish");
    const undo = parentElement.querySelector("#undo");
    const clear = parentElement.querySelector("#clear");
    const status = parentElement.querySelector("#status");
    const { width, height, image, vertices, vertexLimit } = data;
    const saved = JSON.stringify(vertices);
    let draft = drafts.get(parentElement);
    if (!draft || draft.saved !== saved || draft.image !== image) {
        draft = { points: vertices.slice(), closed: vertices.length > 0, saved, image };
        drafts.set(parentElement, draft);
    }

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height);
    photo.setAttribute("width", width);
    photo.setAttribute("height", height);
    photo.setAttribute("href", image);
    let position = draft.points.at(-1) ?? [Math.floor(width / 2) + 0.5, Math.floor(height / 2) + 0.5];

    function render() {
        const { points, closed } = draft;
        const path = closed ? [...points, points[0]] : points;
        guide.setAttribute("points", path.map(pair => pair.join(",")).join(" "));
        guide.classList.toggle("closed", closed);
        markers.replaceChildren(...points.map(([x, y]) => {
            const marker = document.createElementNS(svgNamespace, "circle");
            marker.setAttribute("cx", x);
            marker.setAttribute("cy", y);
            marker.setAttribute("r", 3);
            return marker;
        }));
        finish.disabled = closed || points.length < 3;
        undo.disabled = points.length === 0;
        clear.disabled = points.length === 0;
        status.textContent = closed ? `已闭合 · ${points.length} 个顶点` : `已添加 ${points.length} 个顶点`;
    }

    function moveCursor([x, y]) {
        const clamp = (value, limit) => Math.round(Math.max(0, Math.min(limit, value)) * 100) / 100;
        position = [clamp(x, width), clamp(y, height)];
        cursor.setAttribute("cx", position[0]);
        cursor.setAttribute("cy", position[1]);
    }

    function addPoint() {
        if (draft.closed || draft.points.length >= vertexLimit) return;
        const last = draft.points.at(-1);
        if (last && last[0] === position[0] && last[1] === position[1]) return;
        draft.points.push(position);
        render();
    }

    function save(vertices) {
        draft.saved = JSON.stringify(vertices);
        setStateValue("vertices", vertices);
    }

    svg.onclick = event => {
        const transform = svg.getScreenCTM();
        if (!transform) return;
        const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
        moveCursor([point.x, point.y]);
        addPoint();
    };
    svg.onfocus = () => cursor.setAttribute("visibility", "visible");
    svg.onblur = () => cursor.setAttribute("visibility", "hidden");
    svg.onkeydown = event => {
        const shifts = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        const shift = shifts[event.key];
        if (shift) {
            event.preventDefault();
            const step = event.shiftKey ? 8 : 1;
            moveCursor(position.map((value, index) => value + step * shift[index]));
        } else if (event.key === " ") {
            event.preventDefault();
            addPoint();
        }
    };
    finish.onclick = () => {
        draft.closed = true;
        render();
        save(draft.points.slice());
    };
    undo.onclick = () => {
        const wasClosed = draft.closed;
        draft.closed = false;
        draft.points.pop();
        render();
        if (wasClosed) save([]);
    };
    clear.onclick = () => {
        const wasClosed = draft.closed;
        draft.closed = false;
        draft.points = [];
        render();
        if (wasClosed) save([]);
    };

    moveCursor(position);
    render();
}
