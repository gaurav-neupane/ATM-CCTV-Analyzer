import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { get } from "../api/client";
import { AuthImg, FlagChips, fmtTime, GradeBadge, StatusChip } from "../components/face";
import { type DetectedPerson, FaceMatchDrawer, fmtSegments, type PersonFace } from "../components/FaceMatchDrawer";
import { Badge, Button, Card, Drawer, Empty, ErrorBox, link, PageHeader, Spinner } from "../components/ui";

interface ClipPeopleOut {
  clip_id: string;
  case_id: string;
  orig_name: string;
  status: string;
  scene_mode?: string | null;
  has_atm_zone?: boolean;
  outside_filtered_count?: number;
  people: DetectedPerson[];
}

export default function ClipPeople() {
  const { caseId = "", clipId = "" } = useParams();
  const [matchPerson, setMatchPerson] = useState<DetectedPerson | null>(null);
  const [previewFace, setPreviewFace] = useState<{ person: DetectedPerson; face: PersonFace } | null>(null);
  const [previewPerson, setPreviewPerson] = useState<{ person: DetectedPerson; kind: "head" | "body" } | null>(null);
  const [includeOutside, setIncludeOutside] = useState(false);

  const q = useQuery({
    queryKey: ["clip-people", clipId, includeOutside],
    queryFn: () => get<ClipPeopleOut>(`/clips/${clipId}/detected-people?include_outside=${includeOutside}`),
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      return st && !["indexed", "failed"].includes(st) ? 4000 : false;
    },
  });

  const data = q.data;
  const people = Array.isArray(data?.people) ? data.people : [];
  const outsideCount = Number(data?.outside_filtered_count || 0);

  return (
    <div className="space-y-6">
      <PageHeader
        title={data?.orig_name || "Video People"}
        description={
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
            <Link to={`/cases/${caseId}`} className={link}>
              ← Back to Case
            </Link>
            <span>·</span>
            {data?.status && <StatusChip status={data.status} />}
            {data && (
              <span>
                {people.length} unique {people.length === 1 ? "person" : "people"} detected
              </span>
            )}
          </div>
        }
        actions={
          outsideCount > 0 ? (
            <Button size="sm" variant="outline" onClick={() => setIncludeOutside((v) => !v)}>
              {includeOutside ? `Hide outside ATM (${outsideCount})` : `Show outside ATM (${outsideCount})`}
            </Button>
          ) : undefined
        }
      />

      {q.isLoading && <Spinner />}
      {q.error && <ErrorBox error={q.error} />}

      {data && !people.length && (
        <Card>
          <Empty>
            {["uploaded", "ingesting", "tracking", "tracked", "indexing"].includes(data.status || "")
              ? "Processing on Colab GPU... detected people will appear here automatically."
              : "No people detected inside the ATM in this video yet."}
          </Empty>
        </Card>
      )}

      {data && !!people.length && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {people.map((person, idx) => {
            const faces = Array.isArray(person.faces) ? person.faces : [];
            const mergedFrom = Array.isArray(person.merged_from) ? person.merged_from : [];
            const topFace = faces[0];
            const hasFace = !!topFace;
            const canMatch = person.has_embedding;
            return (
              <Card key={person.track_id} className="flex flex-col gap-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold text-fg">
                      Person #{idx + 1}{" "}
                      <span className="font-mono text-xs font-normal text-muted">(track {person.track_no})</span>
                    </div>
                    <div className="text-xs text-muted">{fmtSegments(person.segments)}</div>
                  </div>
                  <div className="flex flex-wrap justify-end gap-1">
                    {person.outside_zone && <Badge tone="red">Outside ATM</Badge>}
                    {topFace && <GradeBadge grade={topFace.grade} total={topFace.total} />}
                    {mergedFrom.length > 0 && <Badge tone="accent">Merged {mergedFrom.length + 1}</Badge>}
                    {!hasFace && !person.outside_zone && <Badge tone="amber">Fallback crop</Badge>}
                    {!!person.possible_duplicates?.length && (
                      <Badge tone="amber">Possible dup: #{person.possible_duplicates[0].track_no}</Badge>
                    )}
                  </div>
                </div>

                <div className="flex gap-3">
                  <button
                    type="button"
                    disabled={!hasFace && !person.head_url && !person.body_url}
                    onClick={() => {
                      if (hasFace) {
                        setPreviewFace({ person, face: topFace });
                      } else if (person.head_url) {
                        setPreviewPerson({ person, kind: "head" });
                      } else if (person.body_url) {
                        setPreviewPerson({ person, kind: "body" });
                      }
                    }}
                    className="h-32 w-28 shrink-0 overflow-hidden rounded-control border border-line bg-black enabled:cursor-pointer enabled:hover:border-accent"
                    title="Click to view full frame & crop details"
                  >
                    {hasFace ? (
                      <AuthImg
                        path={topFace.crop_url}
                        className="h-full w-full object-cover"
                        alt={`Person ${idx + 1} best face`}
                      />
                    ) : person.head_url ? (
                      <AuthImg
                        path={person.head_url}
                        className="h-full w-full object-cover"
                        alt={`Person ${idx + 1} head crop`}
                      />
                    ) : person.body_url ? (
                      <AuthImg
                        path={person.body_url}
                        className="h-full w-full object-cover"
                        alt={`Person ${idx + 1} body crop`}
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center p-2 text-center text-[11px] text-muted">
                        No image saved
                      </div>
                    )}
                  </button>
                  <div className="flex min-w-0 flex-1 flex-col justify-between gap-2 text-xs">
                    <div className="space-y-1">
                      {hasFace ? (
                        <>
                          <div>
                            Best face: <b>{faces.length}</b> frame{faces.length === 1 ? "" : "s"} captured
                          </div>
                          {topFace.searchable ? (
                            <Badge tone="green">Searchable</Badge>
                          ) : (
                            <Badge tone="amber">Low-quality preview</Badge>
                          )}
                          <FlagChips flags={topFace.flags} />
                        </>
                      ) : (
                        <div className="text-muted">
                          {person.note || "No clear face visible — showing broad head & body crop."}
                        </div>
                      )}
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      <Button
                        size="sm"
                        disabled={!canMatch}
                        onClick={() => setMatchPerson(person)}
                        title={
                          canMatch
                            ? "Search similar faces across all cases & videos"
                            : hasFace
                              ? "Re-run indexing to generate an embedding for this preview face"
                              : "No face detected to match"
                        }
                      >
                        Run Face Match
                      </Button>
                      {!hasFace && (person.head_frame_url || person.body_frame_url || person.frame_url) && (
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() =>
                            setPreviewPerson({ person, kind: person.head_url ? "head" : "body" })
                          }
                        >
                          Full Frame
                        </Button>
                      )}
                    </div>
                  </div>
                </div>

                {faces.length > 0 && (
                  <div className="flex gap-2 overflow-x-auto pt-1">
                    {faces.map((f) => (
                      <button
                        key={f.face_id}
                        type="button"
                        onClick={() => setPreviewFace({ person, face: f })}
                        className="group relative h-16 w-16 shrink-0 overflow-hidden rounded-control border border-line bg-black hover:border-accent"
                        title={`Score ${f.total.toFixed(1)} (${f.grade}) at ${fmtTime(f.pts)}`}
                      >
                        <AuthImg path={f.aligned_url} className="h-full w-full object-cover" />
                        <span className="absolute bottom-0 right-0 rounded-tl bg-black/75 px-1 text-[10px] font-medium text-white">
                          {f.grade}
                        </span>
                      </button>
                    ))}
                  </div>
                )}

                {faces.length === 0 && (person.head_url || person.body_url) && (
                  <div className="flex gap-2 overflow-x-auto pt-1">
                    {person.head_url && (
                      <button
                        type="button"
                        onClick={() => setPreviewPerson({ person, kind: "head" })}
                        className="group relative h-16 w-16 shrink-0 overflow-hidden rounded-control border border-line bg-black hover:border-accent"
                        title="View head crop & boxed full frame"
                      >
                        <AuthImg path={person.head_url} className="h-full w-full object-cover" />
                        <span className="absolute bottom-0 right-0 rounded-tl bg-black/75 px-1 text-[10px] font-medium text-white">
                          Head
                        </span>
                      </button>
                    )}
                    {person.body_url && (
                      <button
                        type="button"
                        onClick={() => setPreviewPerson({ person, kind: "body" })}
                        className="group relative h-16 w-16 shrink-0 overflow-hidden rounded-control border border-line bg-black hover:border-accent"
                        title="View body crop & boxed full frame"
                      >
                        <AuthImg path={person.body_url} className="h-full w-full object-cover" />
                        <span className="absolute bottom-0 right-0 rounded-tl bg-black/75 px-1 text-[10px] font-medium text-white">
                          Body
                        </span>
                      </button>
                    )}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}

      <Drawer
        open={!!previewFace}
        onClose={() => setPreviewFace(null)}
        title={previewFace ? `Face #${previewFace.face.face_id} · ${fmtTime(previewFace.face.pts)}` : "Face"}
      >
        {previewFace && (
          <div className="space-y-4">
            {previewFace.face.frame_url && (
              <div className="overflow-hidden rounded-control border border-line bg-black">
                <AuthImg path={previewFace.face.frame_url} className="w-full object-contain" />
              </div>
            )}
            <div className="flex gap-4">
              <AuthImg path={previewFace.face.crop_url} className="max-h-48 rounded-control border border-line" />
              <AuthImg path={previewFace.face.aligned_url} className="h-28 w-28 rounded-control border border-line" />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <GradeBadge grade={previewFace.face.grade} total={previewFace.face.total} />
              {previewFace.face.searchable ? <Badge tone="green">Searchable</Badge> : <Badge tone="amber">Low-quality preview</Badge>}
            </div>
            <FlagChips flags={previewFace.face.flags} />
          </div>
        )}
      </Drawer>

      <Drawer
        open={!!previewPerson}
        onClose={() => setPreviewPerson(null)}
        title={
          previewPerson
            ? `Track ${previewPerson.person.track_no} · ${previewPerson.kind === "head" ? "Head crop" : "Body crop"}${
                previewPerson.person.frame_pts != null ? ` · ${fmtTime(previewPerson.person.frame_pts)}` : ""
              }`
            : "Detected Person"
        }
      >
        {previewPerson && (() => {
          const p = previewPerson.person;
          const fullFrame =
            previewPerson.kind === "head"
              ? p.head_frame_url || p.body_frame_url || p.frame_url
              : p.body_frame_url || p.head_frame_url || p.frame_url;
          return (
            <div className="space-y-4">
              {fullFrame ? (
                <div className="overflow-hidden rounded-control border border-line bg-black">
                  <AuthImg path={fullFrame} className="w-full object-contain" />
                </div>
              ) : (
                <div className="rounded-control border border-line bg-raised/40 p-3 text-xs text-muted">
                  Full frame not saved for this older indexed track. Re-index this video to generate the boxed full frame.
                </div>
              )}
              <div className="flex flex-wrap gap-4">
                {p.head_url && (
                  <div className="space-y-1 text-center text-xs text-muted">
                    <AuthImg path={p.head_url} className="max-h-48 rounded-control border border-line bg-black" />
                    <div>Head crop</div>
                  </div>
                )}
                {p.body_url && (
                  <div className="space-y-1 text-center text-xs text-muted">
                    <AuthImg path={p.body_url} className="max-h-48 rounded-control border border-line bg-black" />
                    <div>Body crop</div>
                  </div>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {p.outside_zone && <Badge tone="red">Outside ATM</Badge>}
                {!p.outside_zone && <Badge tone="amber">Fallback crop</Badge>}
                {p.inside_atm_score != null && (
                  <span className="text-xs text-muted">Inside-ATM score: {p.inside_atm_score.toFixed(2)}</span>
                )}
              </div>
              {(p.outside_reason || p.note) && (
                <p className="text-xs text-muted">{p.outside_reason || p.note}</p>
              )}
            </div>
          );
        })()}
      </Drawer>

      <FaceMatchDrawer person={matchPerson} onClose={() => setMatchPerson(null)} />
    </div>
  );
}
