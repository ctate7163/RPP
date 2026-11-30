--[[
joss_authors.lua (RPP 1.1.0) - the JOSS front matter's authors and affiliations in pandoc's own output.

JOSS papers name their authors as  authors: [{name, orcid, affiliation: "1, 2"}]  and  affiliations: [{name, index}].
Pandoc's default templates know only  author:  (a list of names), so a plain  pandoc paper.md -o paper.pdf  (what
make_paper.bat ran until 1.1.0) printed the title and the date and no author at all.  JOSS's own renderer (inara)
has a template for those keys; this filter is for the quick local preview:

  pandoc paper.md --lua-filter joss_authors.lua --citeproc ... -o paper.pdf

It sets  author  to the names with their affiliation numbers as superscripts, and puts the numbered affiliations
(and the ORCIDs) under them: in LaTeX through \author{...}, in other formats as plain text.  A paper that already
has  author:  is left as it is.
]]

local function str(x)
  if x == nil then return "" end
  return pandoc.utils.stringify(x)
end

local function latex_escape(s)
  return (s:gsub("\\", "\\textbackslash{}"):gsub("([&%%$#_{}])", "\\%1"):gsub("~", "\\textasciitilde{}"):gsub("%^", "\\textasciicircum{}"))
end

function Meta(meta)
  if meta.author ~= nil or meta.authors == nil then return nil end
  local affs = {}
  for _, a in ipairs(meta.affiliations or {}) do
    affs[#affs + 1] = { index = str(a.index), name = str(a.name) }
  end
  local names, orcids = {}, {}
  for _, au in ipairs(meta.authors) do
    local name = str(au.name)
    local sup = str(au.affiliation):gsub("%s+", "")
    names[#names + 1] = { name = name, sup = sup }
    if au.orcid ~= nil then orcids[#orcids + 1] = name .. ": https://orcid.org/" .. str(au.orcid) end
  end
  if FORMAT:match("latex") or FORMAT:match("beamer") then
    local parts = {}
    for _, n in ipairs(names) do
      parts[#parts + 1] = latex_escape(n.name) .. (n.sup ~= "" and ("\\textsuperscript{" .. latex_escape(n.sup) .. "}") or "")
    end
    local lines = {}
    for _, a in ipairs(affs) do
      lines[#lines + 1] = (a.index ~= "" and ("\\textsuperscript{" .. latex_escape(a.index) .. "}") or "") .. latex_escape(a.name)
    end
    for _, o in ipairs(orcids) do lines[#lines + 1] = "ORCID " .. latex_escape(o) end
    local tex = table.concat(parts, ", ")
    for k, l in ipairs(lines) do                      -- each line its own row of the title's author block, small
      tex = tex .. (k == 1 and "\\\\[0.5em]" or "\\\\") .. "\\small " .. l
    end
    meta.author = pandoc.MetaList({ pandoc.MetaInlines({ pandoc.RawInline("latex", tex) }) })
  else
    local list = {}
    for _, n in ipairs(names) do
      list[#list + 1] = pandoc.MetaInlines({ pandoc.Str(n.name .. (n.sup ~= "" and (" (" .. n.sup .. ")") or "")) })
    end
    for _, a in ipairs(affs) do
      list[#list + 1] = pandoc.MetaInlines({ pandoc.Emph({ pandoc.Str((a.index ~= "" and (a.index .. ". ") or "") .. a.name) }) })
    end
    meta.author = pandoc.MetaList(list)
  end
  return meta
end
