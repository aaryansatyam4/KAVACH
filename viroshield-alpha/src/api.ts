// api.ts
export type ListTargetsResponse = { targets: string[] };

export type UploadTargetResponse = {
    status: "success";
    saved_as: string;   // e.g. "myprotein.pdb"
    target_url: string; // e.g. "/targets/myprotein.pdb" OR full url depending on backend
};

export type GenerateResponse = {
    status: "success";
    target: string;       // e.g. "1hsg.pdb"
    output_name: string;  // e.g. "1hsg_antidote.pdb"
    pdb_url: string;      // full URL from backend: http://localhost:8000/outputs/...
    target_url: string;   // full URL from backend: http://localhost:8000/targets/...
    inference_logs?: { stdout?: string; stderr?: string };
    validation_logs?: { stdout?: string; stderr?: string };
};

export type ApiError = {
    message: string;
    status?: number;
    detail?: any;
};

const API_BASE =
    (import.meta as any).env?.VITE_API_BASE_URL?.replace(/\/+$/, "") ||
    "http://localhost:8000";

async function parseBody(res: Response) {
    const text = await res.text();
    if (!text) return null;
    try {
        return JSON.parse(text);
    } catch {
        return text;
    }
}

async function requestJSON<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, init);
    const data = await parseBody(res);

    if (!res.ok) {
        const err: ApiError = {
            message: "Request failed",
            status: res.status,
            detail: data,
        };
        throw err;
    }

    return data as T;
}

export const api = {
    baseUrl: API_BASE,

    health: () => requestJSON<{ status: string }>("/health"),

    listTargets: () => requestJSON<ListTargetsResponse>("/list-targets"),

    uploadTarget: async (file: File) => {
        const form = new FormData();
        form.append("file", file);

        // IMPORTANT: do NOT set "Content-Type" manually for multipart/form-data
        return requestJSON<UploadTargetResponse>("/upload-target", {
            method: "POST",
            body: form,
        });
    },

    generate: (target: string) =>
        requestJSON<GenerateResponse>("/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target }),
        }),
};